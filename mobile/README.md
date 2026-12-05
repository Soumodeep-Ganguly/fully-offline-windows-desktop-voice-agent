# Luna Remote — Flutter mobile client (scaffold)

A phone remote for the desktop engine. It talks to the app's LAN WebSocket
bridge, receives live state / transcripts / mouth amplitude, sends text and
voice (microphone) questions to the same agent. Pairing is one QR scan from
the desktop tray.

> **Status:** built against Flutter 3.50.2 / Dart 3.14. `flutter analyze` is
> clean, and both `flutter build apk --debug` and a keystore-signed
> `flutter build apk --release` produce installable APKs. Behaviour that needs
> a phone (camera scan, mic meter, permissions prompts) has not been exercised
> on a device.

## Android build

The Android project is checked in (`android/`), so no `flutter create` step is
needed for it:

```bash
cd mobile
flutter pub get
flutter analyze
flutter build apk --debug      # build/app/outputs/flutter-apk/app-debug.apk
flutter install                # or copy the APK to the phone
```

That needs the Flutter SDK plus an Android SDK with platform 36, build-tools,
NDK 28.2 and CMake 3.22 (Gradle installs the pinned versions on first build),
and JDK 17+.

The pubspec requires Dart 3.7+ because `mobile_scanner` 7.x does; run
`flutter --version` and upgrade if needed.

`android/gradle.properties` sets `kotlin.compiler.execution.strategy=in-process`
and disables Kotlin incremental compilation: on Windows the Kotlin daemon
failed to close its incremental caches (`Could not close incremental caches …`)
and the build died in every plugin. Remove those two lines on a machine where
the daemon works if you want faster rebuilds.

iOS is not generated yet; add it with `flutter create . --platforms=ios`
(the `ios/` line in `.gitignore` means it stays untracked until you remove it).

### Release build

The release build is signed with a local keystore, configured through
`android/key.properties` (gitignored, together with the `.jks`):

```properties
storePassword=…
keyPassword=…
keyAlias=luna
storeFile=luna-release.jks
```

`storeFile` is resolved relative to `android/app/`, so the keystore lives at
`android/app/luna-release.jks`. `key.properties.example` shows the layout. To
create a replacement keystore:

```bash
keytool -genkeypair -v -keystore android/app/luna-release.jks -alias luna \
  -keyalg RSA -keysize 2048 -validity 10000 -storetype PKCS12
```

Then build and check the signature:

```bash
flutter build apk --release      # build/app/outputs/flutter-apk/app-release.apk
"$ANDROID_HOME/build-tools/36.0.0/apksigner" verify --print-certs \
  build/app/outputs/flutter-apk/app-release.apk
```

Without `key.properties` the release build silently falls back to the debug key
(so a fresh clone still builds) — check the certificate before shipping. The
APK is signed with APK Signature Scheme v2, which is enough for the app's
minSdk 24 floor if you side-load it; Play Store uploads are re-signed by Play
App Signing anyway.
**Back the keystore and its passwords up**: an app installed from a build signed
with a different key cannot be updated in place, and Play Store uploads are tied
to the key.

### Icon and launch screen

The launcher icon is a crescent moon over a voice waveform on the brand indigo
`#241F52`; the splash uses the same emblem on the same colour, so the OS launch
window and the first Flutter frame blend together. Android 8+ gets an adaptive
icon (`mipmap-anydpi-v26/ic_launcher.xml`), and Android 12+ gets an explicit
splash theme (`values-v31/styles.xml` and `values-night-v31/styles.xml`).

All of it is drawn by `tool/generate_icons.py`, which writes the density
variants into `android/app/src/main/res`:

```bash
cd mobile
../.venv/Scripts/python.exe tool/generate_icons.py
```

It needs Pillow (already in the desktop venv). Colours are defined in
`res/values/colors.xml` and mirrored at the top of the script — change both.

## Enable the bridge on the desktop

The bridge is off by default. Turn it on in the desktop app under
**Settings → Mobile** (enable, port, pairing token — with a **Generate new**
button), or edit `%APPDATA%\LocalVoiceAgent\config.json` directly:

```json
"mobile": {
  "enabled": true,
  "voice_enabled": true,
  "host": "0.0.0.0",
  "port": 8765,
  "token": ""
}
```

`voice_enabled` (default `true`) turns the phone microphone off without
disabling the rest of the remote; it is config-only today. Saving Settings
restarts the bridge, so a port or token change takes effect right away.

On first start the app generates a random token, saves it back, and shows the
full `ws://<lan-ip>:8765?token=...` URL in a tray notification (also in the
log).

## Pairing

Pick **Pair Phone (QR Code)** from the desktop tray menu — it shows a QR code
containing that URL (token included). The same code is displayed on the
desktop's **Settings → Mobile** page, so you can pair without leaving that
dialog open. In the app tap **Scan QR code**, point the camera at it, and the
connect screen fills in host, port and token and connects. The tray dialog
also has a **Copy link** button if scanning is awkward (for example when
testing on the desktop itself).

The bridge must be running for the menu item to produce a code; it is off
until `mobile.enabled` is true.

The app stores the last address it connected to (`shared_preferences`), so a
relaunch opens with host, port and token already filled in. Scanning a new
code, or editing the fields and connecting, replaces it — handy when the
desktop's LAN IP changes.

Firewall: Windows will prompt for inbound access on port 8765 the first time.
Allow it on **private** networks only. Set a `token` if the network is shared.

### Camera and microphone permissions

`mobile_scanner` pulls in CameraX/ML Kit (Android) and AVFoundation/Apple
Vision (iOS); `record` captures the microphone. The generated platform
projects need:

- **Android:** already declared in
  `android/app/src/main/AndroidManifest.xml` — `INTERNET`,
  `ACCESS_NETWORK_STATE`, `RECORD_AUDIO` and `CAMERA` (the camera and
  microphone features are marked `android:required="false"` so the APK still
  installs without them). `minSdk` is the Flutter default 24, which is the
  highest the plugins need (`mobile_scanner`/`record` need 23,
  `shared_preferences` 24).
- **iOS:** add both keys to `ios/Runner/Info.plist`:
  `NSCameraUsageDescription` ("Scan the pairing code shown by the desktop
  app") and `NSMicrophoneUsageDescription` ("Send voice messages to the
  desktop assistant").
- Scanners do not work in the iOS simulator; use a real device.

## Voice input

Tap the microphone button to record, tap again to send. The app streams raw
PCM to the desktop as it records (`record` → `AudioEncoder.pcm16bits`, 16 kHz
mono); the desktop's Whisper model transcribes it and answers in the chat, so
no speech model runs on the phone.

- While recording, the app shows a live level meter (RMS of the PCM it is
  sending, so it reflects the mic itself) and an elapsed-time counter. It
  stops automatically at **55 s**, just under the desktop's 60 s cap.
- Anything shorter than ~0.2 s is rejected as "audio too short".
- The desktop needs a working microphone/STT setup only for its own voice
  features — phone audio just needs the Whisper model installed.
- `hello` advertises `voice` in `features` and the preferred `audio` settings
  when the desktop accepts microphone input.
- The desktop's reply is text only (the phone's audio never plays on the
  desktop), and `voice` events drive the "Transcribing…" indicator.

## Protocol (v1)

Text frames carry JSON; **binary frames** carry PCM16 little-endian audio
between `audio_begin` and `audio_end`.

Server → client:

| type | payload |
| --- | --- |
| `hello` | `agent`, `protocol`, `features` (includes `voice` when enabled), `audio` |
| `state` | `state`: `IDLE` / `LISTENING` / `TRANSCRIBING` / `THINKING` / `SPEAKING` |
| `transcript` | `role`: `user` or `assistant`, `text`, `final` |
| `amplitude` | `level`: 0..1 (throttled to 20/s) |
| `reply` | `text` — full answer to a phone `chat` |
| `error` | `message` |
| `ack` | `id` of the accepted chat or `audio_begin` |
| `voice` | `status`: `received` (with `seconds`) or `transcribing` or `done` |
| `pong` | `time` |

Client → server:

| type | payload |
| --- | --- |
| `chat` | `text`, optional `id` |
| `ping` | — |
| `audio_begin` | `sample_rate`, `channels`, `format` (`pcm_s16le`), optional `id` |
| _binary frame_ | PCM16 LE samples, no header |
| `audio_end` | optional `id` |

Typed chats and voice questions are both answered as **text only** — the
desktop stays quiet, which is the point of a remote in another room.

## Not built yet

- Push notifications when a timer fires while the app is backgrounded.
