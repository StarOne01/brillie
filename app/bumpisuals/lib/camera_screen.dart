import 'dart:typed_data';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'main.dart';
import 'translation_service.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  bool _isProcessing = false;
  String _decodedText = '';
  String _lastSpokenText = '';
  final FlutterTts _flutterTts = FlutterTts();
  final TranslationService _translationService = TranslationService();

  @override
  void initState() {
    super.initState();
    _initCamera();
    _initTts();
    _translationService.initModel();
  }

  Future<void> _initCamera() async {
    if (cameras.isEmpty) return;
    _controller = CameraController(
      cameras[0],
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    try {
      await _controller!.initialize();
      if (mounted) {
        setState(() {});
        await _controller!.startImageStream(_processCameraImage);
      }
    } catch (e) {
      debugPrint('Error initializing camera: $e');
    }
  }

  Future<void> _initTts() async {
    await _flutterTts.setLanguage('en-US');
    await _flutterTts.setPitch(1.0);
    await _flutterTts.setSpeechRate(0.5);
  }

  @override
  void dispose() {
    _controller?.dispose();
    _flutterTts.stop();
    _translationService.dispose();
    super.dispose();
  }

  void _processCameraImage(CameraImage image) {
    if (_isProcessing) return;
    _isProcessing = true;

    _convertAndProcess(image);
  }

  Future<void> _convertAndProcess(CameraImage image) async {
    try {
      final rgba = _yuv420ToRgba(image);
      if (rgba == null) {
        _isProcessing = false;
        return;
      }

      final result = await _translationService.translateBrailleRgba(
        rgba, image.width, image.height,
      );

      if (mounted) {
        setState(() {
          _decodedText = result;
        });
      }

      if (result.isNotEmpty &&
          !result.startsWith('Error') &&
          result != 'No braille characters detected over confidence threshold.' &&
          result != 'No braille found.' &&
          result != 'No objects detected.' &&
          result != _lastSpokenText) {
        _lastSpokenText = result;
        await _flutterTts.speak(result);
      }
    } catch (e) {
      debugPrint('Processing error: $e');
    } finally {
      _isProcessing = false;
    }
  }

  Uint8List? _yuv420ToRgba(CameraImage image) {
    final planes = image.planes;
    if (planes.length < 2) return null;

    final Plane planeY = planes[0];
    int width = image.width;
    int height = image.height;

    Uint8List rgba = Uint8List(width * height * 4);

    if (planes.length == 3) {
      _yuv420PlanarToRgba(rgba, width, height, planeY, planes[1], planes[2]);
    } else {
      _nv21ToRgba(rgba, width, height, planeY, planes[1]);
    }

    return rgba;
  }

  void _yuv420PlanarToRgba(
    Uint8List rgba, int width, int height,
    Plane planeY, Plane planeU, Plane planeV,
  ) {
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        int yi = y * planeY.bytesPerRow + x;
        int yVal = planeY.bytes[yi] & 0xFF;

        int ux = x >> 1;
        int uy = y >> 1;
        int uvI = uy * planeU.bytesPerRow + ux;
        int uVal = planeU.bytes[uvI] & 0xFF;
        int vVal = planeV.bytes[uvI] & 0xFF;

        _yuvToRgbaPixel(rgba, (y * width + x) * 4, yVal, uVal, vVal);
      }
    }
  }

  void _nv21ToRgba(
    Uint8List rgba, int width, int height,
    Plane planeY, Plane planeUV,
  ) {
    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        int yi = y * planeY.bytesPerRow + x;
        int yVal = planeY.bytes[yi] & 0xFF;

        int uvx = x >> 1;
        int uvy = y >> 1;
        int uvI = uvy * planeUV.bytesPerRow + uvx * 2;
        int vVal = planeUV.bytes[uvI] & 0xFF;
        int uVal = planeUV.bytes[uvI + 1] & 0xFF;

        _yuvToRgbaPixel(rgba, (y * width + x) * 4, yVal, uVal, vVal);
      }
    }
  }

  void _yuvToRgbaPixel(Uint8List rgba, int pi, int y, int u, int v) {
    int r = (y + 1.4022 * (v - 128)).round().clamp(0, 255);
    int g = (y - 0.3456 * (u - 128) - 0.7145 * (v - 128)).round().clamp(0, 255);
    int b = (y + 1.7710 * (u - 128)).round().clamp(0, 255);
    rgba[pi] = r;
    rgba[pi + 1] = g;
    rgba[pi + 2] = b;
    rgba[pi + 3] = 255;
  }

  Future<void> _replayAudio() async {
    if (_decodedText.isNotEmpty && !_isProcessing) {
      await _flutterTts.speak(_decodedText);
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_controller == null || !_controller!.value.isInitialized) {
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(
        title: const Text('Bumpisuals'),
        actions: [
          IconButton(
            icon: const Icon(Icons.volume_up),
            onPressed: _replayAudio,
            tooltip: 'Replay Audio',
          ),
        ],
      ),
      body: Stack(
        children: [
          Positioned.fill(
            child: CameraPreview(_controller!),
          ),

          if (_decodedText.isNotEmpty)
            Positioned(
              bottom: 120,
              left: 20,
              right: 20,
              child: Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.black.withValues(alpha: 0.7),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(
                  _decodedText,
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                  textAlign: TextAlign.center,
                ),
              ),
            ),

          if (_isProcessing)
            const Positioned(
              top: 8,
              right: 8,
              child: SizedBox(
                width: 20,
                height: 20,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: Colors.tealAccent,
                ),
              ),
            ),
        ],
      ),
    );
  }
}
