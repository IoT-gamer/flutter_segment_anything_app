import 'dart:io';
import 'package:bloc/bloc.dart';
import 'package:equatable/equatable.dart';
import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:gal/gal.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import '../models/segmentation_models.dart';
import '../services/image_processing.dart';

part 'segmentation_state.dart';

class SegmentationCubit extends Cubit<SegmentationState> {
  static const _encoderAssetPath = 'assets/models/edgetam_encoder.onnx';
  static const _decoderAssetPath = 'assets/models/edgetam_decoder.onnx';
  static const _modelInputSize = 1024;

  OrtSession? _encoderSession;
  OrtSession? _decoderSession;

  // Cached encoder output tensors for the current image
  OrtValue? _imageEmbed;
  OrtValue? _highResFeats0;
  OrtValue? _highResFeats1;

  // Cached static zero-mask inputs for the decoder
  OrtValue? _emptyMaskInput;
  OrtValue? _noMaskFlag;

  // Cached raw decoder outputs so morphology toggles don't re-run inference
  List<double>? _cachedLowResMasks;
  List<double>? _cachedIouPredictions;

  SegmentationCubit() : super(const SegmentationState()) {
    _initOrtSessions();
  }

  Future<void> _initOrtSessions() async {
    emit(state.copyWith(status: SegmentationStatus.loadingModels));
    try {
      _encoderSession = await OnnxRuntime().createSessionFromAsset(
        _encoderAssetPath,
      );
      _decoderSession = await OnnxRuntime().createSessionFromAsset(
        _decoderAssetPath,
      );

      // Pre-allocate static decoder mask inputs once
      _emptyMaskInput = await OrtValue.fromList(
        Float32List(1 * 1 * 256 * 256),
        [1, 1, 256, 256],
      );
      _noMaskFlag = await OrtValue.fromList(Float32List.fromList([0.0]), [1]);

      emit(state.copyWith(status: SegmentationStatus.modelsReady));
    } catch (e) {
      emit(
        state.copyWith(
          status: SegmentationStatus.failure,
          errorMessage: 'Failed to load models: $e',
        ),
      );
    }
  }

  Future<void> _disposeEncoderCache() async {
    await _imageEmbed?.dispose();
    await _highResFeats0?.dispose();
    await _highResFeats1?.dispose();
    _imageEmbed = null;
    _highResFeats0 = null;
    _highResFeats1 = null;
    _cachedLowResMasks = null;
    _cachedIouPredictions = null;
  }

  Future<void> pickImage() async {
    if (_encoderSession == null) return;

    final picker = ImagePicker();
    final pickedFile = await picker.pickImage(source: ImageSource.gallery);

    if (pickedFile != null) {
      final imageFile = File(pickedFile.path);
      final imageBytes = await imageFile.readAsBytes();
      final originalImage = img.decodeImage(imageBytes);

      if (originalImage == null) {
        emit(
          state.copyWith(
            status: SegmentationStatus.failure,
            errorMessage: 'Failed to decode selected image.',
          ),
        );
        return;
      }

      // Show image immediately while encoding embeddings in the background
      emit(
        state.copyWith(
          status: SegmentationStatus.processing,
          imageFile: imageFile,
          originalImage: originalImage,
          displayImageData: imageBytes,
          points: [],
          clearMask: true,
          clearBox: true,
        ),
      );

      try {
        await _disposeEncoderCache();

        final imageTensor = await _preprocessImage(originalImage);
        final encoderInputs = {'image': imageTensor};
        final encoderOutputs = await _encoderSession!.run(encoderInputs);
        await imageTensor.dispose();

        _imageEmbed = encoderOutputs['image_embed'];
        _highResFeats0 = encoderOutputs['high_res_feats_0'];
        _highResFeats1 = encoderOutputs['high_res_feats_1'];

        emit(state.copyWith(status: SegmentationStatus.success));
      } catch (e) {
        debugPrint('Encoder Error: $e');
        emit(
          state.copyWith(
            status: SegmentationStatus.failure,
            errorMessage: 'Failed to encode image: $e',
          ),
        );
      }
    }
  }

  void addPoint(Offset originalPoint) {
    final newPoint = SegmentationPoint(
      point: originalPoint,
      label: state.currentPointLabel,
    );
    final updatedPoints = List<SegmentationPoint>.from(state.points)
      ..add(newPoint);
    emit(state.copyWith(points: updatedPoints));
    _runDecoder();
  }

  void clearPoints() {
    _cachedLowResMasks = null;
    _cachedIouPredictions = null;
    emit(
      state.copyWith(
        points: [],
        maskImageData: null,
        clearMask: true,
        clearBox: true,
        status: SegmentationStatus.success,
      ),
    );
  }

  void setPointLabel(int label) {
    emit(state.copyWith(currentPointLabel: label));
  }

  void toggleBoxMode() {
    emit(state.copyWith(isBoxMode: !state.isBoxMode));
  }

  void updateBoundingBox(Rect? box) {
    emit(state.copyWith(boundingBox: box));
  }

  void submitBoundingBox() {
    _runDecoder();
  }

  void setClassName(String name) {
    emit(state.copyWith(className: name));
  }

  void toggleFillHoles(bool value) {
    emit(state.copyWith(fillHoles: value));
    _runPostProcessingOnly();
  }

  void toggleRemoveIslands(bool value) {
    emit(state.copyWith(removeIslands: value));
    _runPostProcessingOnly();
  }

  void toggleSelectLargestArea(bool value) {
    emit(state.copyWith(selectLargestArea: value));
    _runPostProcessingOnly();
  }

  Future<void> _runDecoder() async {
    if (_decoderSession == null ||
        _imageEmbed == null ||
        _highResFeats0 == null ||
        _highResFeats1 == null ||
        state.originalImage == null ||
        state.displayImageData == null) {
      return;
    }

    emit(state.copyWith(status: SegmentationStatus.processing));

    Map<String, OrtValue>? pointData;
    Map<String, OrtValue>? decoderOutputs;

    try {
      pointData = await _preprocessPoints();

      final Map<String, OrtValue> decoderInputs = {
        'image_embed': _imageEmbed!,
        'high_res_feats_0': _highResFeats0!,
        'high_res_feats_1': _highResFeats1!,
        'point_coords': pointData['onnx_coord']!,
        'point_labels': pointData['onnx_label']!,
        'mask_input': _emptyMaskInput!,
        'has_mask_input': _noMaskFlag!,
      };

      decoderOutputs = await _decoderSession!.run(decoderInputs);
      final lowResMasks = decoderOutputs['low_res_masks']!;
      final iouPredictions = decoderOutputs['iou_predictions']!;

      _cachedLowResMasks = (await lowResMasks.asFlattenedList()).cast<double>();
      _cachedIouPredictions = (await iouPredictions.asFlattenedList())
          .cast<double>();

      await _runPostProcessingOnly();
    } catch (e) {
      debugPrint('Segmentation Error: $e');
      emit(
        state.copyWith(
          status: SegmentationStatus.failure,
          errorMessage: 'Error during segmentation: $e',
        ),
      );
    } finally {
      // Dispose per-tap tensors to prevent native memory leaks
      if (pointData != null) {
        for (final tensor in pointData.values) {
          await tensor.dispose();
        }
      }
      if (decoderOutputs != null) {
        for (final tensor in decoderOutputs.values) {
          await tensor.dispose();
        }
      }
    }
  }

  Future<void> _runPostProcessingOnly() async {
    if (_cachedLowResMasks == null ||
        _cachedIouPredictions == null ||
        state.originalImage == null ||
        state.displayImageData == null) {
      return;
    }

    emit(state.copyWith(status: SegmentationStatus.processing));

    try {
      final params = IsolateParams(
        lowResMasksList: _cachedLowResMasks!,
        iouPredictionsList: _cachedIouPredictions!,
        originalWidth: state.originalImage!.width,
        originalHeight: state.originalImage!.height,
        originalImageBytes: state.displayImageData!,
        fillHoles: state.fillHoles,
        removeIslands: state.removeIslands,
        selectLargestArea: state.selectLargestArea,
      );

      final IsolateResult result = await compute(
        processAndCompositeInIsolate,
        params,
      );

      emit(
        state.copyWith(
          status: SegmentationStatus.success,
          maskImageData: result.maskImageBytes,
        ),
      );
    } catch (e) {
      debugPrint('Post-processing Error: $e');
      emit(
        state.copyWith(
          status: SegmentationStatus.failure,
          errorMessage: 'Error during mask post-processing: $e',
        ),
      );
    }
  }

  Future<void> saveImage() async {
    if (state.originalImage == null || state.maskImageData == null) {
      return;
    }
    final maskImage = img.decodePng(state.maskImageData!);
    if (maskImage == null) return;

    emit(state.copyWith(status: SegmentationStatus.saving));

    try {
      final hasAccess = await Gal.hasAccess();
      if (!hasAccess) {
        final status = await Gal.requestAccess();
        if (!status) {
          emit(
            state.copyWith(
              status: SegmentationStatus.failure,
              errorMessage: 'Storage permission is required to save images.',
            ),
          );
          return;
        }
      }

      final finalImage = img.Image(
        width: state.originalImage!.width,
        height: state.originalImage!.height,
        numChannels: 4,
      );

      for (int y = 0; y < finalImage.height; y++) {
        for (int x = 0; x < finalImage.width; x++) {
          final originalPixel = state.originalImage!.getPixel(x, y);
          final maskPixel = maskImage.getPixel(x, y);
          finalImage.setPixelRgba(
            x,
            y,
            originalPixel.r.toInt(),
            originalPixel.g.toInt(),
            originalPixel.b.toInt(),
            maskPixel.a.toInt(),
          );
        }
      }

      if (state.className.isNotEmpty) {
        finalImage.addTextData({'className': state.className});
      }

      final pngBytes = img.encodePng(finalImage);
      final tempDir = await getTemporaryDirectory();
      final tempPath =
          '${tempDir.path}/segmented_${DateTime.now().millisecondsSinceEpoch}.png';
      final tempFile = await File(tempPath).writeAsBytes(pngBytes);
      await Gal.putImage(tempFile.path);

      emit(state.copyWith(status: SegmentationStatus.success));
    } catch (e) {
      emit(
        state.copyWith(
          status: SegmentationStatus.failure,
          errorMessage: 'Failed to save image: $e',
        ),
      );
    }
  }

  // Preprocessing functions (can be kept private within the cubit)
  Future<OrtValue> _preprocessImage(img.Image image) async {
    final resizedImage = img.copyResize(
      image,
      width: _modelInputSize,
      height: _modelInputSize,
    );
    final inputData = Float32List(1 * 3 * _modelInputSize * _modelInputSize);
    final mean = [123.675, 116.28, 103.53];
    final std = [58.395, 57.12, 57.375];
    int pixelIndex = 0;
    for (int c = 0; c < 3; c++) {
      for (int y = 0; y < _modelInputSize; y++) {
        for (int x = 0; x < _modelInputSize; x++) {
          final pixel = resizedImage.getPixel(x, y);
          double value = (c == 0)
              ? pixel.r.toDouble()
              : (c == 1)
              ? pixel.g.toDouble()
              : pixel.b.toDouble();
          inputData[pixelIndex++] = (value - mean[c]) / std[c];
        }
      }
    }
    return OrtValue.fromList(inputData, [
      1,
      3,
      _modelInputSize,
      _modelInputSize,
    ]);
  }

  Future<Map<String, OrtValue>> _preprocessPoints() async {
    final List<double> pointCoordsList = [];
    final List<double> pointLabelsList = [];
    final int originalWidth = state.originalImage!.width;
    final int originalHeight = state.originalImage!.height;

    for (final p in state.points) {
      final double modelTapX = p.point.dx * (_modelInputSize / originalWidth);
      final double modelTapY = p.point.dy * (_modelInputSize / originalHeight);
      pointCoordsList.addAll([modelTapX, modelTapY]);
      pointLabelsList.add(p.label.toDouble());
    }

    if (state.boundingBox != null) {
      final box = state.boundingBox!;
      final double modelStartX = box.left * (_modelInputSize / originalWidth);
      final double modelStartY = box.top * (_modelInputSize / originalHeight);
      final double modelEndX = box.right * (_modelInputSize / originalWidth);
      final double modelEndY = box.bottom * (_modelInputSize / originalHeight);

      pointCoordsList.addAll([modelStartX, modelStartY, modelEndX, modelEndY]);
      pointLabelsList.addAll([2.0, 3.0]);
    }

    final int numPoints = pointLabelsList.length;

    if (numPoints == 0) {
      pointCoordsList.addAll([0.0, 0.0]);
      pointLabelsList.add(0.0);
    }

    final coordValue = await OrtValue.fromList(
      Float32List.fromList(pointCoordsList),
      [1, numPoints == 0 ? 1 : numPoints, 2],
    );
    final labelValue = await OrtValue.fromList(
      Float32List.fromList(pointLabelsList),
      [1, numPoints == 0 ? 1 : numPoints],
    );

    return {'onnx_coord': coordValue, 'onnx_label': labelValue};
  }

  @override
  Future<void> close() async {
    await _disposeEncoderCache();
    await _emptyMaskInput?.dispose();
    await _noMaskFlag?.dispose();
    await _encoderSession?.close();
    await _decoderSession?.close();
    return super.close();
  }
}
