import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:record/record.dart';

import 'lan_client.dart';
import 'pairing.dart';
import 'scan_screen.dart';

void main() {
  runApp(const LunaRemoteApp());
}

class LunaRemoteApp extends StatelessWidget {
  const LunaRemoteApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Luna Remote',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF7C5CFF),
          brightness: Brightness.dark,
        ),
      ),
      home: const ConnectScreen(),
    );
  }
}

/// Pairing screen: scan the QR code from the desktop tray, or type the host,
/// port and token from its tray message.
class ConnectScreen extends StatefulWidget {
  const ConnectScreen({super.key});

  @override
  State<ConnectScreen> createState() => _ConnectScreenState();
}

class _ConnectScreenState extends State<ConnectScreen> {
  final TextEditingController _host = TextEditingController(text: '192.168.1.10');
  final TextEditingController _port = TextEditingController(text: '8765');
  final TextEditingController _token = TextEditingController();
  final BridgeStore _store = BridgeStore();
  bool _restored = false;

  @override
  void initState() {
    super.initState();
    _restore();
  }

  Future<void> _restore() async {
    final BridgeTarget? last = await _store.load();
    if (last == null || !mounted) return;
    setState(() {
      _host.text = last.host;
      _port.text = last.port;
      _token.text = last.token;
      _restored = true;
    });
  }

  @override
  void dispose() {
    _host.dispose();
    _port.dispose();
    _token.dispose();
    super.dispose();
  }

  void _connect() {
    final String host = _host.text.trim();
    final String port = _port.text.trim();
    if (host.isEmpty || port.isEmpty) return;
    final BridgeTarget target = BridgeTarget(
      host: host,
      port: port,
      token: _token.text.trim(),
    );
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (BuildContext context) => HomeScreen(target: target),
      ),
    );
  }

  /// Pair by scanning the desktop's QR code: fills the fields and connects.
  Future<void> _scan() async {
    final BridgeTarget? target = await Navigator.of(context).push<BridgeTarget>(
      MaterialPageRoute<BridgeTarget>(
        builder: (BuildContext context) => const ScanScreen(),
      ),
    );
    if (target == null || !mounted) return;
    _host.text = target.host;
    _port.text = target.port;
    _token.text = target.token;
    _connect();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Connect to Luna')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: <Widget>[
          const Text(
            'Scan the pairing code from the desktop tray ("Pair Phone (QR '
            'Code)") or Settings → Mobile, or enter the address shown there. '
            'Both devices must be on the same Wi-Fi network.',
          ),
          const SizedBox(height: 16),
          FilledButton.tonalIcon(
            onPressed: _scan,
            icon: const Icon(Icons.qr_code_scanner),
            label: const Text('Scan QR code'),
          ),
          if (_restored)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Text(
                'Using your last paired address — edit it below if the desktop '
                'moved to a new one.',
                style: Theme.of(context).textTheme.bodySmall,
                textAlign: TextAlign.center,
              ),
            ),
          const SizedBox(height: 24),
          TextField(
            controller: _host,
            decoration: const InputDecoration(
              labelText: 'Desktop IP',
              hintText: '192.168.1.10',
              border: OutlineInputBorder(),
            ),
            keyboardType: TextInputType.url,
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _port,
            decoration: const InputDecoration(
              labelText: 'Port',
              border: OutlineInputBorder(),
            ),
            keyboardType: TextInputType.number,
          ),
          const SizedBox(height: 12),
          TextField(
            controller: _token,
            decoration: const InputDecoration(
              labelText: 'Token',
              helperText: 'Filled in by the QR scan; shown in the tray message',
              border: OutlineInputBorder(),
            ),
            autocorrect: false,
          ),
          const SizedBox(height: 24),
          FilledButton.icon(
            onPressed: _connect,
            icon: const Icon(Icons.wifi),
            label: const Text('Connect'),
          ),
        ],
      ),
    );
  }
}

class _Line {
  const _Line(this.role, this.text);

  final String role; // "user", "assistant" or "system"
  final String text;
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key, required this.target});

  final BridgeTarget target;

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  late final LanClient _client;
  final BridgeStore _store = BridgeStore();
  bool _addressSaved = false;
  final List<StreamSubscription<dynamic>> _subs = <StreamSubscription<dynamic>>[];
  final List<_Line> _lines = <_Line>[];
  final TextEditingController _input = TextEditingController();
  final ScrollController _scroll = ScrollController();

  LinkStatus _status = LinkStatus.connecting;
  String _agent = 'Luna';
  String _state = 'IDLE';
  double _level = 0;

  // Voice: the phone streams PCM16 to the desktop, which transcribes it.
  final AudioRecorder _recorder = AudioRecorder();
  StreamSubscription<Uint8List>? _voiceSub;
  bool _recording = false;
  String _voiceStatus = '';

  // Live feedback while recording: a level meter from the mic itself and a
  // running clock so the take is obviously being captured.
  static const int _maxRecordSeconds = 55; // desktop rejects > 60 s
  Timer? _meterTimer;
  DateTime? _recordStarted;
  Duration _elapsed = Duration.zero;
  double _micLevel = 0;

  @override
  void initState() {
    super.initState();
    _client = LanClient(url: widget.target.url);
    _subs.add(_client.status.listen((LinkStatus status) {
      if (mounted) setState(() => _status = status);
      // A dropped link means the desktop threw the partial utterance away.
      if (status != LinkStatus.online && _recording) {
        _stopVoice(send: false);
      }
    }));
    _subs.add(_client.events.listen(_onEvent));
    _client.connect();
  }

  @override
  void dispose() {
    for (final StreamSubscription<dynamic> sub in _subs) {
      sub.cancel();
    }
    _voiceSub?.cancel();
    _meterTimer?.cancel();
    _recorder.dispose();
    _client.dispose();
    _input.dispose();
    _scroll.dispose();
    super.dispose();
  }

  void _onEvent(LanEvent event) {
    if (!mounted) return;
    setState(() {
      switch (event.type) {
        case 'hello':
          _agent = (event.data['agent'] as String?) ?? 'Luna';
          // The bridge accepted us — this is the address worth remembering.
          if (!_addressSaved) {
            _addressSaved = true;
            unawaited(_store.save(widget.target));
          }
          break;
        case 'state':
          _state = (event.data['state'] as String?) ?? 'IDLE';
          break;
        case 'transcript':
          _addLine(event.role, event.text);
          break;
        case 'reply':
          _addLine('assistant', event.text);
          break;
        case 'error':
          _voiceStatus = '';
          _addLine('system', (event.data['message'] as String?) ?? 'error');
          break;
        case 'amplitude':
          _level = (event.data['level'] as num?)?.toDouble() ?? 0;
          break;
        case 'voice':
          final String status = (event.data['status'] as String?) ?? '';
          if (status == 'received' || status == 'transcribing') {
            _voiceStatus = 'Transcribing on the desktop…';
          } else if (status == 'done') {
            _voiceStatus = '';
          }
          break;
      }
    });
  }

  Future<void> _toggleMic() async {
    if (_recording) {
      await _stopVoice();
      return;
    }
    if (_status != LinkStatus.online) {
      setState(() => _addLine('system',
          'Not connected to the desktop — reconnect before using the mic.'));
      return;
    }
    try {
      if (!await _recorder.hasPermission()) {
        if (!mounted) return;
        setState(() => _addLine('system',
            'Microphone access is off. Allow it for Luna Remote in the system '
            'settings, then try again.'));
        return;
      }
      final Stream<Uint8List> stream = await _recorder.startStream(
        const RecordConfig(
          encoder: AudioEncoder.pcm16bits,
          sampleRate: 16000,
          numChannels: 1,
          autoGain: true,
          echoCancel: true,
          noiseSuppress: true,
        ),
      );
      _client.sendAudioBegin();
      _voiceSub = stream.listen(
        _onAudioChunk,
        onError: (Object error) => _voiceFailed('Microphone error: $error'),
      );
      _recordStarted = DateTime.now();
      _meterTimer?.cancel();
      _meterTimer = Timer.periodic(
        const Duration(milliseconds: 100),
        (_) => _onMeterTick(),
      );
      if (!mounted) return;
      setState(() {
        _recording = true;
        _elapsed = Duration.zero;
        _micLevel = 0;
        _voiceStatus = 'Listening — tap the stop button when you are done';
      });
    } catch (error) {
      _voiceFailed('Could not start the microphone: $error');
    }
  }

  /// One PCM16 frame from the recorder: forward it and light up the meter.
  void _onAudioChunk(Uint8List chunk) {
    _client.sendAudioChunk(chunk);
    final double level = _chunkLevel(chunk);
    if (!mounted) return;
    setState(() {
      // Fast attack, slow release — a meter that flickers is unreadable.
      _micLevel = math.max(level, _micLevel * 0.6);
    });
  }

  /// RMS of a 16-bit little-endian mono frame, in [0, 1].
  double _chunkLevel(Uint8List chunk) {
    final int samples = chunk.lengthInBytes ~/ 2;
    if (samples == 0) return 0;
    final ByteData data = ByteData.sublistView(chunk);
    final int step = samples > 2048 ? samples ~/ 2048 : 1;
    double sum = 0;
    int used = 0;
    for (int i = 0; i < samples; i += step) {
      final double value = data.getInt16(i * 2, Endian.little) / 32768.0;
      sum += value * value;
      used++;
    }
    return used == 0 ? 0 : math.sqrt(sum / used);
  }

  void _onMeterTick() {
    if (!mounted || !_recording) return;
    final DateTime? started = _recordStarted;
    final Duration elapsed = started == null
        ? _elapsed
        : DateTime.now().difference(started);
    setState(() {
      _elapsed = elapsed;
      _micLevel *= 0.85; // decay while quiet.
    });
    if (elapsed.inSeconds >= _maxRecordSeconds) {
      // Stop the ticker first so a late tick cannot send a second audio_end.
      _meterTimer?.cancel();
      _meterTimer = null;
      unawaited(_stopAtLimit());
    }
  }

  Future<void> _stopAtLimit() async {
    await _stopVoice();
    if (!mounted) return;
    setState(() => _voiceStatus =
        'Reached the ${_maxRecordSeconds}s limit — sending to the desktop…');
  }

  Future<void> _stopVoice({bool send = true}) async {
    try {
      await _recorder.stop();
    } catch (_) {
      // Stopping an already-stopped recorder is harmless.
    }
    await _voiceSub?.cancel();
    _voiceSub = null;
    _meterTimer?.cancel();
    _meterTimer = null;
    _recordStarted = null;
    if (send) _client.sendAudioEnd();
    if (!mounted) return;
    setState(() {
      _recording = false;
      _micLevel = 0;
      _voiceStatus = send ? 'Sending to the desktop…' : '';
    });
  }

  void _voiceFailed(String message) {
    _recorder.stop().ignore();
    _voiceSub?.cancel();
    _voiceSub = null;
    _meterTimer?.cancel();
    _meterTimer = null;
    _recordStarted = null;
    _client.sendAudioEnd();
    if (!mounted) return;
    setState(() {
      _recording = false;
      _micLevel = 0;
      _voiceStatus = '';
      _addLine('system', message);
    });
  }

  static String _formatClock(Duration duration) {
    final int seconds = duration.inSeconds;
    return '${seconds ~/ 60}:${(seconds % 60).toString().padLeft(2, '0')}';
  }

  void _addLine(String role, String text) {
    if (text.trim().isEmpty) return;
    _lines.add(_Line(role, text));
    // Keep the list bounded — this is a remote, not an archive.
    if (_lines.length > 200) _lines.removeAt(0);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) {
        _scroll.animateTo(
          _scroll.position.maxScrollExtent,
          duration: const Duration(milliseconds: 200),
          curve: Curves.easeOut,
        );
      }
    });
  }

  void _send() {
    final String text = _input.text;
    if (text.trim().isEmpty) return;
    _client.sendChat(text);
    // The server echoes it back as a transcript event, so it is not added here.
    _input.clear();
  }

  Color _statusColor(BuildContext context) {
    switch (_status) {
      case LinkStatus.online:
        return Colors.greenAccent;
      case LinkStatus.connecting:
        return Colors.amberAccent;
      case LinkStatus.offline:
        return Colors.redAccent;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('$_agent · $_state'),
        actions: <Widget>[
          Padding(
            padding: const EdgeInsets.only(right: 16),
            child: Icon(Icons.circle, size: 12, color: _statusColor(context)),
          ),
        ],
      ),
      body: Column(
        children: <Widget>[
          if (_recording)
            Container(
              width: double.infinity,
              color: Theme.of(context).colorScheme.secondaryContainer,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
              child: Row(
                children: <Widget>[
                  const Icon(Icons.fiber_manual_record,
                      size: 12, color: Colors.redAccent),
                  const SizedBox(width: 8),
                  Text(
                    '${_formatClock(_elapsed)} / '
                    '${_formatClock(const Duration(seconds: _maxRecordSeconds))}',
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(3),
                      child: LinearProgressIndicator(
                        // Speech RMS is small (~0.05–0.2), so scale it up
                        // enough to be a useful "is my mic working" meter.
                        value: (_micLevel * 6).clamp(0.0, 1.0).toDouble(),
                        minHeight: 6,
                        backgroundColor: Theme.of(context)
                            .colorScheme
                            .onSecondaryContainer
                            .withAlpha(38),
                      ),
                    ),
                  ),
                ],
              ),
            )
          else if (_voiceStatus.isNotEmpty)
            Container(
              width: double.infinity,
              color: Theme.of(context).colorScheme.secondaryContainer,
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
              child: Text(_voiceStatus, textAlign: TextAlign.center),
            ),
          if (_status == LinkStatus.offline)
            MaterialBanner(
              content: const Text('Disconnected — retrying…'),
              actions: <Widget>[
                TextButton(
                  onPressed: _client.connect,
                  child: const Text('Retry now'),
                ),
              ],
            ),
          LinearProgressIndicator(
            value: _level.clamp(0.0, 1.0).toDouble(),
            minHeight: 3,
          ),
          Expanded(
            child: ListView.builder(
              controller: _scroll,
              padding: const EdgeInsets.all(12),
              itemCount: _lines.length,
              itemBuilder: (BuildContext context, int index) {
                final _Line line = _lines[index];
                final bool mine = line.role == 'user';
                final bool system = line.role == 'system';
                return Align(
                  alignment: mine ? Alignment.centerRight : Alignment.centerLeft,
                  child: Container(
                    margin: const EdgeInsets.symmetric(vertical: 4),
                    padding: const EdgeInsets.symmetric(
                        horizontal: 14, vertical: 10),
                    constraints: BoxConstraints(
                      maxWidth: MediaQuery.of(context).size.width * 0.8,
                    ),
                    decoration: BoxDecoration(
                      color: system
                          ? Colors.redAccent.withAlpha(51)
                          : mine
                              ? Theme.of(context).colorScheme.primaryContainer
                              : Theme.of(context).cardColor,
                      borderRadius: BorderRadius.circular(16),
                    ),
                    child: Text(line.text),
                  ),
                );
              },
            ),
          ),
          SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.all(8),
              child: Row(
                children: <Widget>[
                  Expanded(
                    child: TextField(
                      controller: _input,
                      textInputAction: TextInputAction.send,
                      onSubmitted: (_) => _send(),
                      decoration: const InputDecoration(
                        hintText: 'Ask Luna…',
                        border: OutlineInputBorder(),
                        isDense: true,
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  IconButton(
                    onPressed: _toggleMic,
                    tooltip: _recording ? 'Stop and send' : 'Talk to Luna',
                    icon: Icon(
                      _recording ? Icons.stop_circle : Icons.mic,
                      color: _recording ? Colors.redAccent : null,
                    ),
                  ),
                  const SizedBox(width: 4),
                  IconButton.filled(
                    onPressed: _send,
                    icon: const Icon(Icons.send),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
