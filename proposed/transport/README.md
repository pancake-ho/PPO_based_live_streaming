# GStreamer prototype

The transmitter encodes H.264 and sends RTP over UDP. The receiver returns control decisions over a second UDP port. This optional path requires PyGObject, GStreamer 1.0 with GstVideo bindings and plugins for x264, H.264 parsing and decoding, RTP, UDP, appsrc and appsink.

Run the receiver and transmitter in separate terminals from the repository root. The default source is a moving test pattern.

```bash
python -m proposed.transport.rx --ctrl-host 127.0.0.1 --ctrl-port 5001
```

```bash
python -m proposed.transport.tx --dest-host 127.0.0.1 --rtp-port 5000 --ctrl-port 5001
```

Use `--show` on a receiver with an X display. For two hosts, set the transmitter destination to the receiver address and the receiver control host to the transmitter address. Use a trusted network. The UDP messages have no authentication.

The receiver can load a four-rate actor with `--actor PATH` for inference at 0.8, 1.2, 2.4 and 4.8 Mbps. The simulation actor has 20 outputs and is incompatible. The earlier online trainer relied on a missing reward method and could silently use zero rewards. Its [source](https://github.com/pancake-ho/PPO_based_live_streaming/tree/34f531679e42139edb53039c59f9c6f7587934d2/Playback) remains available in Git history.

The automated tests exercise message formats, receiver weights and stall accounting. An end-to-end stream requires a separate GStreamer runtime check.
