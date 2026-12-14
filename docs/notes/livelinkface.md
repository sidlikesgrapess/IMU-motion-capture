# Notes: iPhone face stream via Epic's Live Link Face

Decision: there is no Mac, so the iPhone does not run our own app (`ios/HeadCap`, shelved). It runs Epic's free
**Live Link Face** app and sends only the face (52 ARKit blendshapes). The helmet iPhone therefore provides **no head
position or head orientation**; the chest Android phone is the only phone (root position, absolute yaw). The head
segment's orientation comes from its IMU node like every other segment.

Code: `host/mocap/livelink.py` (decoder), `Ingest._on_face` / `Ingest.face_blendshapes` (`ingest.py`), the face socket in
`PhoneIO` (`io_phone.py`), the fallback in `Pipeline._blendshapes` (`pipeline.py`). Tests: `host/tests/test_livelink.py`.

## Packet format (version 6, one UDP datagram per video frame, default port 11111)

All multi-byte values **big endian**.

| Field | Type | Confidence |
| --- | --- | --- |
| packet version | `u8` = 6 | high: both parsers and the Epic forum post agree |
| device id length, device id | `u32`, `char[n]` (UTF-8, no terminator) | high |
| subject name length, subject name | `u32`, `char[n]` | high |
| frame, subframe, fps, fps denominator | `i32`, `f32`, `i32`, `i32` | medium: the field sizes agree in both parsers, the meaning of `subframe` as a float is from one of them; the host ignores all four |
| value count | `u8` = 61 | high |
| values | `f32[61]` | high for the count and the order below |

Values 0..51 are the blendshapes in the app's own order (not ARKit's alphabetical order):
EyeBlinkLeft, EyeLookDownLeft, EyeLookInLeft, EyeLookOutLeft, EyeLookUpLeft, EyeSquintLeft, EyeWideLeft, the same seven for
the right eye, JawForward, JawLeft, JawRight, JawOpen, MouthClose, MouthFunnel, MouthPucker, MouthLeft, MouthRight,
MouthSmileLeft/Right, MouthFrownLeft/Right, MouthDimpleLeft/Right, MouthStretchLeft/Right, MouthRollLower, MouthRollUpper,
MouthShrugLower, MouthShrugUpper, MouthPressLeft/Right, MouthLowerDownLeft/Right, MouthUpperUpLeft/Right, BrowDownLeft/Right,
BrowInnerUp, BrowOuterUpLeft/Right, CheekPuff, CheekSquintLeft/Right, NoseSneerLeft/Right, TongueOut (confidence: high, the two
parsers list the identical 52 names and indices). Values 52..54 are HeadYaw, HeadPitch, HeadRoll and 55..60 the left and right
eye yaw, pitch, roll (confidence: high for the order; **low for the unit and sign**: `PyLiveLinkFace` documents -1..1,
nothing was checked on a device). `livelink.py` reorders 0..51 into `protocol.ARKIT_BLENDSHAPES` order, clips them to
[0, 1] and maps NaN to 0 (the aelzeiny parser also clips to [0, 1]). The head rotation is decoded
(`LiveLinkFacePacket.head_rotation`) but not used by the pipeline.

Cross-check of the version field: `PyLiveLinkFace` reads the first 4 bytes as a little-endian int and then a fixed
37-byte `$`+UUID; the other parser reads a `u8` and then a big-endian `u32` length. These are the same bytes: `06 00 00 00
24 ...`, where `0x24` is both the length 36 and the character `$`. The decoder uses the `u8` + length model, which also
handles device ids of other lengths.

## Sources

* Epic Developer Community forum, "Unreal Live Link (UDP packet format)",
  <https://forums.unrealengine.com/t/unreal-live-link-udp-packet-format/472878>: field list for PacketVersion 6 (UE5),
  citing `FAppleARKitLiveLinkRemoteListener::Tick` in Unreal's `AppleARKitLiveLinkSource.cpp`. Does not state endianness
  or the head rotation values.
* aelzeiny, `Live-Link-Face-iPhone-App-Deserialization`, `livelink.py`,
  <https://github.com/aelzeiny/Live-Link-Face-iPhone-App-Deserialization>: a parser reverse-engineered from that C++ file and
  a captured stream (`nc -ul 11111`); source of the byte order, `ifii` frame time and the 61-name enum.
* JimWest, `PyLiveLinkFace`, <https://github.com/JimWest/PyLiveLinkFace> (`pylivelinkface/pylivelinkface.py`): a second,
  independent encoder/decoder with the same layout (it also encodes a packet the app's receivers accept).

Not reached: Epic's own Live Link Face documentation page (it returned no text to the fetch tool) and the Unreal source
(GitHub access to the Epic org needs an account). The packet layout is therefore **confirmed by two community parsers and
one forum post, not by reading Epic's source**, and not tested against a real iPhone. The first real capture should be
decoded with `decode_livelink_face`; if `n_decode_errors` counts up, dump a datagram and compare it with this table.

## Host design

* Source id **5** in `.mclg` (`protocol.SRC_FACE`): the payload is the raw datagram, exactly as received. Ingest decodes it
  on replay like every other source, so logs written by `run_live.py --record` / `record.py` replay the face too. Old logs
  contain no source 5 and replay bit-identically (`tools/replay.py --check-determinism` on `logs/reference/*.mclg`).
* `PhoneIO` opens a second UDP socket on `network.face.port` (default 11111) when `network.face.enabled`. The socket is
  separate from the HCAP socket (39540) because the app picks the target port itself.
* `Pipeline._blendshapes`: blendshapes from an HCAP phone (the shelved HeadCap app) win if present, otherwise the latest
  Live Link Face frame. A face frame older than 0.5 s of log time (`ingest.FACE_MAX_AGE_US`) is dropped, after which
  `PoseFrame.blendshapes` is `None` and MPOS / VMC send no face.
* **Time**: the app's frame time is its own timecode and there is no clock sync, so the face frame is stamped with the host
  arrival time and used as "latest" at every 100 Hz tick. The body is evaluated 40 ms in the past (`solver.latency_ms`);
  the face is not delayed, so it runs ahead of the body by that 40 ms minus the extra face latency (ARKit processing plus
  Wi-Fi, a few tens of ms, not measured). Both are of the same order, so the face lags or leads the body by well under a
  frame at 60 fps. Jitter of the Wi-Fi shows directly in the face. No delay knob was added: measure with a real take first.
* The helmet iPhone entry in `config/network.yaml` (`iphone17`, device 0) is idle. Pipeline with the Android phone alone
  and face-only iPhone is covered by `test_face_only_iphone_reaches_poseframe_mpos_and_vmc`.

## Unverified

Everything about a real iPhone: the app's settings screen and defaults (target address entry, port 11111, "ARKit" streaming
mode as opposed to the MetaHuman Animator mode, a head rotation toggle) are from memory of the app and community posts, not
from Epic's documentation fetched here. Frame rate (60 fps assumed), head rotation units, and the face latency are unmeasured.
