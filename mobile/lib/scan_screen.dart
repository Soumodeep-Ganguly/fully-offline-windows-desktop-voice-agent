import 'package:flutter/material.dart';
import 'package:mobile_scanner/mobile_scanner.dart';

import 'pairing.dart';

/// Camera view that returns the [BridgeTarget] from a scanned pairing QR.
///
/// Pops with null when the user backs out, so the caller can stay put.
class ScanScreen extends StatefulWidget {
  const ScanScreen({super.key});

  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> {
  final MobileScannerController _controller = MobileScannerController(
    formats: const <BarcodeFormat>[BarcodeFormat.qrCode],
    detectionSpeed: DetectionSpeed.noDuplicates,
  );

  bool _handled = false;
  String? _error;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _onDetect(BarcodeCapture capture) {
    if (_handled) return;
    for (final Barcode barcode in capture.barcodes) {
      final String? raw = barcode.rawValue;
      if (raw == null || raw.isEmpty) continue;
      final BridgeTarget? target = BridgeTarget.parse(raw);
      if (target == null) {
        setState(() => _error =
            'That code is not a Luna bridge link — open "Pair Phone (QR Code)" '
            'in the desktop tray menu.');
        continue;
      }
      _handled = true;
      Navigator.of(context).pop(target);
      return;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Scan pairing code')),
      backgroundColor: Colors.black,
      body: Stack(
        fit: StackFit.expand,
        children: <Widget>[
          MobileScanner(
            controller: _controller,
            onDetect: _onDetect,
            errorBuilder:
                (BuildContext context, MobileScannerException error) {
              return Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Text(
                    'Camera unavailable (${error.errorCode}).\n'
                    'Allow camera access for Luna Remote and try again.',
                    textAlign: TextAlign.center,
                  ),
                ),
              );
            },
          ),
          Align(
            alignment: Alignment.bottomCenter,
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(20),
              color: Colors.black54,
              child: Text(
                _error ?? 'Point the camera at the QR code on your desktop.',
                textAlign: TextAlign.center,
                style: TextStyle(
                  color: _error == null ? Colors.white : Colors.redAccent,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}
