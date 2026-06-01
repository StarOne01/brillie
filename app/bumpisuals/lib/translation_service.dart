import 'dart:io';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:onnxruntime/onnxruntime.dart';

class Detection {
  final double x;
  final double y;
  final double w;
  final double h;
  final double conf;
  final int classId;

  Detection(this.x, this.y, this.w, this.h, this.conf, this.classId);
}

class TranslationService {
  OrtSession? _session;
  static const int inputWidth = 640;
  static const int inputHeight = 640;
  static const double confThreshold = 0.5;

  static const int _letterSignCls = 7;
  static const int _capitalCls = 55;
  static const int _numberCls = 59;

  final Map<int, String> _charMap = {
    0: 'a', 1: ',', 2: 'b', 4: 'k', 6: 'l',
    8: 'c', 9: 'i', 10: 'f', 11: 'í', 12: 'm', 13: 's', 14: 'p',
    16: 'e', 18: 'h', 20: 'o', 22: 'r', 24: 'd', 25: 'j', 26: 'g',
    28: 'n', 29: 't', 30: 'q', 35: '-', 36: 'u', 38: 'v', 39: 'à',
    44: 'x', 46: 'â', 49: '.', 50: 'ú', 51: '!', 52: 'z', 54: 'á',
    57: 'w', 58: 'ã', 60: 'y',
  };

  final Map<int, String> _digitMap = {
    0: '1', 2: '2', 8: '3', 24: '4', 16: '5',
    10: '6', 26: '7', 18: '8', 9: '9', 25: '0',
  };

  Future<void> initModel() async {
    try {
      OrtEnv.instance.init();
      final modelData = await rootBundle.load('assets/models/best.onnx');
      final bytes = modelData.buffer.asUint8List();
      final sessionOptions = OrtSessionOptions();
      _session = OrtSession.fromBuffer(bytes, sessionOptions);
      debugPrint('ONNX model initialized successfully.');
    } catch (e) {
      debugPrint('Error initializing ONNX runtime: $e');
    }
  }

  void dispose() {
    _session?.release();
    OrtEnv.instance.release();
  }

  Future<String> translateBraille(String imagePath) async {
    if (_session == null) return 'Error: Model not loaded';

    try {
      final imageFile = File(imagePath);
      final imageBytes = await imageFile.readAsBytes();
      final decodedImage = img.decodeImage(imageBytes);
      if (decodedImage == null) return 'Error: Could not decode image.';

      final inputData = _imageToInputData(decodedImage);
      return _runInference(inputData);
    } catch (e) {
      debugPrint('Inference error: $e');
      return 'Error processing image: $e';
    }
  }

  Future<String> translateBrailleRgba(
      Uint8List rgbaBytes, int width, int height) async {
    if (_session == null) return 'Error: Model not loaded';

    try {
      final inputData = _rgbaToInputData(rgbaBytes, width, height);
      return _runInference(inputData);
    } catch (e) {
      debugPrint('Inference error: $e');
      return 'Error processing image: $e';
    }
  }

  Float32List _imageToInputData(img.Image image) {
    final resized = img.copyResize(image, width: inputWidth, height: inputHeight);
    final output = Float32List(3 * inputHeight * inputWidth);

    for (int oy = 0; oy < inputHeight; oy++) {
      for (int ox = 0; ox < inputWidth; ox++) {
        final pixel = resized.getPixel(ox, oy);
        final int pi = oy * inputWidth + ox;
        output[0 * inputHeight * inputWidth + pi] = pixel.r / 255.0;
        output[1 * inputHeight * inputWidth + pi] = pixel.g / 255.0;
        output[2 * inputHeight * inputWidth + pi] = pixel.b / 255.0;
      }
    }

    return output;
  }

  Float32List _rgbaToInputData(
      Uint8List rgbaBytes, int width, int height) {
    final output = Float32List(3 * inputHeight * inputWidth);

    for (int oy = 0; oy < inputHeight; oy++) {
      for (int ox = 0; ox < inputWidth; ox++) {
        final int sx = (ox * width) ~/ inputWidth;
        final int sy = (oy * height) ~/ inputHeight;
        final int srcIdx = (sy * width + sx) * 4;
        final int pi = oy * inputWidth + ox;

        output[pi] = rgbaBytes[srcIdx] / 255.0;
        output[1 * inputHeight * inputWidth + pi] =
            rgbaBytes[srcIdx + 1] / 255.0;
        output[2 * inputHeight * inputWidth + pi] =
            rgbaBytes[srcIdx + 2] / 255.0;
      }
    }

    return output;
  }

  Future<String> _runInference(Float32List inputData) async {
    final inputName =
        _session!.inputNames.isNotEmpty ? _session!.inputNames.first : 'images';
    final inputTensor = OrtValueTensor.createTensorWithDataList(
        inputData, [1, 3, inputHeight, inputWidth]);
    final runOptions = OrtRunOptions();
    final outputs = _session!.run(runOptions, {inputName: inputTensor});

    inputTensor.release();
    runOptions.release();

    if (outputs.isEmpty || outputs[0] == null) return 'No objects detected.';

    final outputTensor = outputs[0]!;
    final outputValue = outputTensor.value;
    outputTensor.release();

    if (outputValue is! List<List<List<double>>> || outputValue.isEmpty) {
      return 'No braille found.';
    }

    final predictions = outputValue[0];
    final List<Detection> detections = [];

    for (final pred in predictions) {
      final double conf = pred[4];
      if (conf > confThreshold) {
        detections.add(Detection(
            pred[0], pred[1], pred[2], pred[3], conf, pred[5].toInt()));
      }
    }

    if (detections.isEmpty) {
      return 'No braille characters detected over confidence threshold.';
    }

    detections.sort((a, b) => a.y.compareTo(b.y));

    final List<List<Detection>> lines = [];
    List<Detection> currentLine = [];
    double currentLineY = -1.0;
    const double lineHeightThreshold = 40.0;

    for (final det in detections) {
      if (currentLine.isEmpty) {
        currentLine.add(det);
        currentLineY = det.y;
      } else {
        if ((det.y - currentLineY).abs() < lineHeightThreshold) {
          currentLine.add(det);
        } else {
          lines.add(currentLine);
          currentLine = [det];
          currentLineY = det.y;
        }
      }
    }
    if (currentLine.isNotEmpty) lines.add(currentLine);

    for (final line in lines) {
      line.sort((a, b) => a.x.compareTo(b.x));
    }

    final StringBuffer result = StringBuffer();
    for (final line in lines) {
      result.write(_decodeLine(line));
      result.write('\n');
    }

    return result.toString().trim();
  }

  String _decodeLine(List<Detection> detections) {
    final StringBuffer text = StringBuffer();
    bool inNumber = false;
    int i = 0;

    while (i < detections.length) {
      final int cls = detections[i].classId;

      if (cls == _numberCls) {
        inNumber = true;
        i++;
      } else if (cls == _capitalCls) {
        if (i + 1 < detections.length) {
          final int nextCls = detections[i + 1].classId;
          final String? ch = _charMap[nextCls];
          if (ch != null) text.write(ch.toUpperCase());
          i += 2;
        } else {
          i++;
        }
      } else if (cls == _letterSignCls) {
        inNumber = false;
        i++;
      } else {
        if (inNumber && _digitMap.containsKey(cls)) {
          text.write(_digitMap[cls]);
        } else {
          inNumber = false;
          text.write(_charMap[cls] ?? '?');
        }
        i++;
      }
    }

    return text.toString();
  }
}
