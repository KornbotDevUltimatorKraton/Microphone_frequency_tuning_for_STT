# USB Microphone Calibration & Far-Field Speech Buffer Tutorial (Orange Pi Zero 3W)

A step-by-step engineering tutorial showing **how to measure your raw microphone signal first**, **how to plug the measured numbers into every formula**, and **how the calibrated buffer feeds offline Speech-to-Text (`SenseVoice` / `Vosk`)**.

---

## Step 1: Discover & Lock the USB Sound Card (`card 0`)

Before measuring anything, verify the USB audio card index and mixer controls:

```bash
# 1. List USB devices and ALSA capture hardware
lsusb
arecord -l

# 2. Inspect all mixer controls on card 0 (look for Mic Playback loopback, Capture gain, AGC)
amixer -c 0
```

**What we found on Orange Pi Zero 3W (`1b3f:2008` Generalplus USB Audio):**
- `card 0: Device [USB Audio Device], device 0`
- `Mic Playback` was **`[on]` at 93%** (routing mic straight into speaker = loopback!)
- `Mic Capture` was **`24/30` (+24 dB)** and `Auto Gain Control` was **`off`**

Force USB Audio to always boot as `card 0` (`/etc/modprobe.d/alsa-usb-first.conf` + `/etc/asound.conf`):
```bash
echo 'options snd-usb-audio index=0' | sudo tee /etc/modprobe.d/alsa-usb-first.conf
sudo tee /etc/asound.conf > /dev/null << 'EOF'
pcm.!default {
    type asym
    playback.pcm { type plug; slave.pcm "hw:Device,0" }
    capture.pcm  { type plug; slave.pcm "hw:Device,0" }
}
ctl.!default { type hw; card "Device" }
EOF
```

---

## Step 2: Measure Raw Noise Floor, Clipping & Dominant Frequency (FFT Probe)

Run this Python probe on the Orange Pi to read the **raw data required before setting any formula parameter**:

```bash
python3 - << 'EOF'
import subprocess, sounddevice as sd, numpy as np

# 1. Check native sample rate supported by the USB mic
for i, d in enumerate(sd.query_devices()):
    if d['max_input_channels'] > 0:
        print(f"[{i}] {d['name']} | in={d['max_input_channels']} | default_sr={d['default_samplerate']}")

# 2. Mute loopback and sweep hardware Capture gain while measuring RMS, Peak, and Dominant Frequency
subprocess.run(['amixer', '-c', '0', 'sset', 'Mic', 'playback', 'mute'], stdout=subprocess.DEVNULL)
subprocess.run(['amixer', '-c', '0', 'sset', 'Auto Gain Control', 'off'], stdout=subprocess.DEVNULL)

for cap in (24, 18, 12, 6):
    subprocess.run(['amixer', '-c', '0', 'sset', 'Mic', 'capture', str(cap)], stdout=subprocess.DEVNULL)
    rec = sd.rec(int(44100 * 0.8), samplerate=44100, channels=1, dtype='float32', device=0)
    sd.wait()
    x = rec.flatten()
    x_ac = x - np.mean(x)
    rms = np.sqrt(np.mean(x_ac ** 2))
    peak = np.max(np.abs(x_ac))
    fft = np.abs(np.fft.rfft(x_ac))
    freqs = np.fft.rfftfreq(len(x_ac), 1.0 / 44100)
    dom_hz = freqs[np.argmax(fft)]
    print(f"Cap={cap:2d} | raw_rms={rms:.4f} | peak={peak:.4f} | dom_hz={dom_hz:.1f} Hz")
EOF
```

### Real Measured Output on Orange Pi Zero 3W
| `Mic Capture` | `AGC` | Raw RMS | Raw Peak | Dominant Freq | Diagnosis |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `24` | `off` | `0.5047` | `0.8586` | **`50.0 Hz`** | Heavy 50 Hz AC mains hum, near clipping (`> 0.85`) |
| `27` | **`on`** | — | **Clipped!** | `150/250/350 Hz` | Hardware AGC clipped 50 Hz sine → square-wave harmonics inside speech band (`noise = 0.2075`!) |
| **`18`** | **`off`** | **`0.1602`** | **`0.2771`** | **`50.0 Hz`** | **Sweet spot:** Clean analog headroom (`< 0.3` peak), zero clipping harmonics |

**Key Rule Learned:** Never let raw `peak` exceed `~0.35` while idle, and keep hardware `AGC = off` when 50 Hz hum is present.

---

## Step 3: Measure Noise Floor *After* Bandpass Filter (Verify SNR Gain)

Test a 4th-order Butterworth speech bandpass (`180 – 3800 Hz`) on the live mic to verify how much the noise floor drops:

```bash
python3 - << 'EOF'
import sounddevice as sd, numpy as np
from scipy import signal

sr = 44100
sos = signal.butter(4, [180.0, 3800.0], btype='bandpass', fs=sr, output='sos')
rec = sd.rec(int(sr * 1.0), samplerate=sr, channels=1, dtype='float32', device=0)
sd.wait()
x = rec.flatten()
y = signal.sosfilt(sos, x)
print(f"Raw RMS = {np.sqrt(np.mean(x**2)):.5f} -> Filtered (180-3800 Hz) RMS = {np.sqrt(np.mean(y**2)):.5f}")
EOF
```

**Real Measured Result (`Cap = 18`, `AGC = off`):**
- Raw RMS: **`0.1602`** → Filtered RMS: **`0.0060`** (**~27× noise reduction**, `~28.5 dB` cleaner!).

---

## Step 4: Step-by-Step Formulas & Worked Calibration Example

Using our measured inputs:
- Native capture rate: $f_s = 44100\text{ Hz}$
- Target ASR sample rate: $f_{\text{asr}} = 16000\text{ Hz}$
- Measured filtered idle noise floor: $\sigma_0 = 0.0060$

### Formula 1 — Chunk Size & Pre-Roll Ring Buffer
Choose a fast chunk duration $\Delta t = 32\text{ ms}$ (`0.032 s`) for responsive Voice Activity Detection (VAD):
$$N_{\text{chunk}} = \text{round}(f_s \cdot \Delta t) = \text{round}(44100 \times 0.032) = 1411\text{ samples}$$
Hold $M = 8$ chunks in a `deque(maxlen=8)` pre-roll buffer so the soft first syllable of a word is never clipped:
$$T_{\text{preroll}} = M \cdot \Delta t = 8 \times 32\text{ ms} = 256\text{ ms}$$

### Formula 2 — Stateful 4th-Order Butterworth Bandpass Filter
To strip `50 / 100 / 150 Hz` mains hum and `> 3.8 kHz` hiss **without chunk-boundary clicks**, pass the filter state `zi` from chunk to chunk using Second-Order Sections (SOS):
$$H(z) = \prod_{k=1}^{4} \frac{b_{0k} + b_{1k} z^{-1} + b_{2k} z^{-2}}{1 + a_{1k} z^{-1} + a_{2k} z^{-2}}$$
- Attenuation slope: **`24 dB/octave`** outside `[180 Hz, 3800 Hz]`.
- Execution time on Orange Pi Zero 3W (`scipy.signal.sosfilt`): **`0.15 ms/chunk`** (`< 0.5%` of a 32 ms chunk).

### Formula 3 — Chunk RMS Energy & Startup Median Calibration
Compute the Root-Mean-Square (RMS) energy of each filtered chunk $y[n]$:
$$\text{RMS}_t = \sqrt{\frac{1}{N_{\text{chunk}}} \sum_{n=0}^{N_{\text{chunk}}-1} y[n]^2}$$
During the first `0.65 s` ($\approx 20$ chunks, discarding the first `4` filter warm-up chunks), compute the **median** (immune to a sudden bump or click):
$$\sigma_0 = \text{median}(\{\text{RMS}_5, \dots, \text{RMS}_{20}\}) = 0.0060$$

### Formula 4 — Adaptive Idle Noise Tracking (EMA) & Hysteresis VAD
While idle (not speaking), slowly track room-noise changes using an Exponential Moving Average with $\alpha = 0.015$:
$$\sigma_t = (1 - \alpha)\,\sigma_{t-1} + \alpha\,\text{RMS}_t = 0.985\,\sigma_{t-1} + 0.015\,\text{RMS}_t$$
- Effective adaptation time constant:
  $$\tau \approx \frac{\Delta t}{\alpha} = \frac{0.032}{0.015} \approx 2.13\text{ s}$$
- **Speech start threshold** (`1.6×` noise floor, minimum `0.005`):
  $$\theta_{\text{start}} = \max(0.005,\; 1.6 \cdot \sigma_t) = \max(0.005,\; 1.6 \times 0.0060) = 0.0096$$
- **Speech keep-alive threshold** (`0.85×` Schmitt-trigger hysteresis so quiet syllables mid-word don't chop the sentence):
  $$\theta_{\text{keep}} = 0.85 \cdot \theta_{\text{start}} = 0.85 \times 0.0096 = 0.0082$$

### Formula 5 — End-of-Speech Silence Trim & Minimum Utterance Guard
When $\text{RMS}_t \le \theta_{\text{keep}}$ continuously for $T_{\text{sil}} = 0.22\text{ s}$ (or total speech hits $T_{\max} = 8.0\text{ s}$):
- Trim the trailing silence tail (keeping `80 ms` pad so final consonants aren't clipped):
  $$K_{\text{trim}} = \left\lfloor \frac{T_{\text{sil}} - 0.08}{\Delta t} \right\rfloor = \left\lfloor \frac{0.22 - 0.08}{0.032} \right\rfloor = 4\text{ chunks}$$
- Discard micro-glitches shorter than `0.25 s` ($L < 0.25 \cdot f_s = 11025$ samples).

### Formula 6 — Resample to `16 kHz` & 99.5th-Percentile Far-Field Boost
1. Linearly resample from $44100\text{ Hz}$ to $16000\text{ Hz}$:
   $$L_{16\text{k}} = \text{round}\!\left(L_{44.1\text{k}} \cdot \frac{16000}{44100}\right)$$
2. Boost quiet far-field speech using the **99.5th percentile** $P_{99.5}(|s|)$ (ignores single pop spikes) toward `0.80` target peak, capped at `35×`:
   $$g = \min\!\left(35.0,\; \frac{0.80}{P_{99.5}(|s|)}\right), \qquad \hat{s}[n] = \text{clip}\big(g \cdot s[n],\; -1.0,\; 1.0\big)$$
   *Example:* If a distant voice has $P_{99.5}(|s|) = 0.04$, then $g = \min(35.0, 0.80/0.04) = 20.0\times$, lifting it cleanly to `0.80` peak for SenseVoice!

---

## Step 5: Quick Tuning Cheatsheet

| Symptom | Parameter to Adjust | Direction |
| :--- | :--- | :--- |
| False triggers on quiet room noise | `1.6` VAD multiplier (line 323 & 355) | Increase `1.6 → 1.9` |
| Doesn't hear soft voice from far away | `1.6` VAD multiplier / `capture_level` | Keep `capture_level=18`, lower `1.6 → 1.45` or raise `max_gain=45.0` |
| Cuts off between two words | `silence_timeout` (line 269) | Increase `0.22 s → 0.35 s` |
| Slow response after finishing a command | `silence_timeout` (line 269) | Lower `0.35 s → 0.20 s` |
| First syllable of `"stand up"` is clipped | `preroll` `maxlen` (line 297) | Increase `8 → 10` (`320 ms`) |
