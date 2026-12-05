import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:web_socket_channel/web_socket_channel.dart';

/// Connection state as the UI cares about it.
enum LinkStatus { connecting, online, offline }

/// One decoded server event. `type` is one of: hello, state, transcript,
/// amplitude, reply, error, ack, pong.
class LanEvent {
  const LanEvent(this.type, this.data);

  final String type;
  final Map<String, dynamic> data;

  String get text => (data['text'] as String?) ?? '';
  String get role => (data['role'] as String?) ?? 'assistant';

  @override
  String toString() => 'LanEvent($type, $data)';
}

/// Thin WebSocket client for the desktop engine's LAN bridge.
///
/// The protocol is JSON text frames plus binary PCM frames for voice:
///  server -> hello | state | transcript | amplitude | reply | error | ack |
///            voice
///  client -> chat | ping | audio_begin | audio_end, plus binary PCM16 chunks
///
/// Voice flow: [sendAudioBegin], any number of [sendAudioChunk] binary frames,
/// then [sendAudioEnd]. The desktop transcribes the utterance and answers with
/// `transcript` + `reply`, like a typed chat.
///
/// Reconnects every 3 seconds until [dispose] is called, so a sleeping phone
/// picks the session back up when the network returns.
class LanClient {
  LanClient({required this.url});

  final String url;

  final StreamController<LanEvent> _events =
      StreamController<LanEvent>.broadcast();
  final StreamController<LinkStatus> _status =
      StreamController<LinkStatus>.broadcast();

  WebSocketChannel? _channel;
  StreamSubscription<dynamic>? _subscription;
  Timer? _retry;
  bool _disposed = false;
  int _nextId = 0;
  int? _audioId;
  LinkStatus _last = LinkStatus.offline;

  Stream<LanEvent> get events => _events.stream;
  Stream<LinkStatus> get status => _status.stream;
  LinkStatus get lastStatus => _last;

  void connect() {
    if (_disposed) return;
    _retry?.cancel();
    _setStatus(LinkStatus.connecting);
    try {
      final WebSocketChannel channel = WebSocketChannel.connect(Uri.parse(url));
      _channel = channel;
      _subscription = channel.stream.listen(
        _onData,
        onError: (Object error) => _onDisconnected(),
        onDone: _onDisconnected,
        cancelOnError: true,
      );
    } catch (_) {
      _onDisconnected();
    }
  }

  void sendChat(String text) {
    final String trimmed = text.trim();
    if (trimmed.isEmpty) return;
    final WebSocketChannel? channel = _channel;
    if (channel == null) return;
    channel.sink.add(jsonEncode(<String, dynamic>{
      'type': 'chat',
      'id': ++_nextId,
      'text': trimmed,
    }));
  }

  /// Begin a voice utterance; the server acknowledges it and then expects
  /// binary [sendAudioChunk] frames until [sendAudioEnd].
  void sendAudioBegin({int sampleRate = 16000, int channels = 1}) {
    final WebSocketChannel? channel = _channel;
    if (channel == null) return;
    final int id = ++_nextId;
    _audioId = id;
    channel.sink.add(jsonEncode(<String, dynamic>{
      'type': 'audio_begin',
      'id': id,
      'format': 'pcm_s16le',
      'sample_rate': sampleRate,
      'channels': channels,
    }));
  }

  /// One raw PCM16 little-endian chunk from the microphone.
  void sendAudioChunk(Uint8List bytes) {
    final WebSocketChannel? channel = _channel;
    if (channel == null || bytes.isEmpty) return;
    channel.sink.add(bytes);
  }

  void sendAudioEnd() {
    final WebSocketChannel? channel = _channel;
    if (channel == null || _audioId == null) return;
    channel.sink.add(jsonEncode(<String, dynamic>{
      'type': 'audio_end',
      'id': _audioId,
    }));
    _audioId = null;
  }

  void _onData(dynamic raw) {
    if (raw is! String) return;
    final Object? decoded = jsonDecode(raw);
    if (decoded is! Map<String, dynamic>) return;
    final String type = (decoded['type'] as String?) ?? 'unknown';
    if (type == 'hello') _setStatus(LinkStatus.online);
    if (!_events.isClosed) _events.add(LanEvent(type, decoded));
  }

  void _onDisconnected() {
    _audioId = null;
    _setStatus(LinkStatus.offline);
    if (_disposed) return;
    _retry?.cancel();
    _retry = Timer(const Duration(seconds: 3), connect);
  }

  void _setStatus(LinkStatus next) {
    _last = next;
    if (!_status.isClosed) _status.add(next);
  }

  void dispose() {
    _disposed = true;
    _retry?.cancel();
    _subscription?.cancel();
    _channel?.sink.close();
    _events.close();
    _status.close();
  }
}
