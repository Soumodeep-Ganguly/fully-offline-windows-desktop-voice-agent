import 'package:shared_preferences/shared_preferences.dart';

/// A parsed desktop bridge address, as printed by the desktop's "Pair Phone
/// (QR Code)" dialog: `ws://192.168.1.10:8765?token=…`.
class BridgeTarget {
  const BridgeTarget({
    required this.host,
    required this.port,
    required this.token,
  });

  final String host;
  final String port;
  final String token;

  /// Matches `config/defaults.json` (`mobile.port`) for typed-in addresses.
  static const String defaultPort = '8765';

  /// Parse a scanned QR payload, or null when it is not a bridge link.
  static BridgeTarget? parse(String raw) {
    final Uri? uri = Uri.tryParse(raw.trim());
    if (uri == null || uri.scheme != 'ws' || uri.host.isEmpty) return null;
    final String port = uri.hasPort ? uri.port.toString() : defaultPort;
    return BridgeTarget(
      host: uri.host,
      port: port,
      token: uri.queryParameters['token'] ?? '',
    );
  }

  String get query => token.isEmpty
      ? ''
      : '?token=${Uri.encodeQueryComponent(token)}';

  String get url => 'ws://$host:$port$query';

  @override
  String toString() => url;
}

/// Remembers the last address the user connected to, so reopening the app
/// (or coming back from the home screen) starts pre-filled.
class BridgeStore {
  static const String _hostKey = 'bridge_host';
  static const String _portKey = 'bridge_port';
  static const String _tokenKey = 'bridge_token';

  final SharedPreferencesAsync _prefs = SharedPreferencesAsync();

  Future<BridgeTarget?> load() async {
    final String host = (await _prefs.getString(_hostKey)) ?? '';
    if (host.isEmpty) return null;
    final String port =
        (await _prefs.getString(_portKey)) ?? BridgeTarget.defaultPort;
    final String token = (await _prefs.getString(_tokenKey)) ?? '';
    return BridgeTarget(host: host, port: port, token: token);
  }

  Future<void> save(BridgeTarget target) async {
    await _prefs.setString(_hostKey, target.host);
    await _prefs.setString(_portKey, target.port);
    await _prefs.setString(_tokenKey, target.token);
  }
}
