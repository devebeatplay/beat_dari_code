"""
beat_dari_kode.py — Bikin beat 100% dari kode (devbeatplay)
Versi video pertama: 120 BPM, beat dibangun lapis demi lapis lalu DROP.
rekomendasi versi python yg digunakan 3.13
Cara pakai:
    pip install numpy scipy
    python beat_dari_kode.py || py beat_dari_kode.py

Hasilnya: file "beat_dari_kode.wav" di folder yang sama.
Coba ganti angka-angka di bagian PENGATURAN, terus jalankan ulang!
"""
import wave
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

# ============================================================
# PENGATURAN — ubah-ubah di sini
# ============================================================
BPM = 120 # untuk mengatur bit per menit
NAMA_FILE = "beat_dari_kode.wav" # ganti nama file yg sesuai keinginan

# Pola 16 langkah per bar: "x" = bunyi, "." = diam
POLA = {
    "kick":   "x...x...x...x...",
    "snare":  "....x.......x...",
    "hat":    "xxxxxxxxxxxxxxxx",
    "bass":   "x..x..x...x.x...",
    "melodi": "x.x..x.x..x.x.x.",
}

# Bar ke berapa tiap lapis mulai bunyi (beat terbentuk lapis demi lapis)
MASUK = {"kick": 0, "snare": 2, "hat": 4, "bass": 6, "melodi": 8}
DROP_MULAI = 12          # mulai bar ini: semua lapis + pad + clap + crash
JUMLAH_BAR = 20          # total panjang lagu

# Progresi akord Am - F - C - G (nomor nada MIDI, 60 = C tengah)
AKORD = ["Am", "F", "C", "G"]
BASS_AKAR = {"Am": 45, "F": 41, "C": 48, "G": 43}
PAD = {"Am": [57, 60, 64], "F": [53, 57, 60], "C": [55, 60, 64], "G": [55, 59, 62]}
# Nada melodi untuk tiap "x" di POLA["melodi"] (7 pukulan per bar), skala A minor
MELODI = {"Am": [76, 72, 69, 72, 76, 74, 72], "F": [72, 69, 65, 69, 72, 74, 72],
          "C": [72, 76, 79, 76, 74, 72, 67], "G": [74, 71, 67, 71, 74, 76, 74]}

# ============================================================
# ALAT BANTU
# ============================================================
SR = 44100                       # sample rate (sampel per detik)
BAR = 60 / BPM * 4               # durasi 1 bar (detik)
LANGKAH = BAR / 16               # durasi 1 langkah (not 1/16)
rng = np.random.default_rng(7)


def waktu(durasi):
    """Deret waktu 0..durasi detik."""
    return np.arange(int(durasi * SR)) / SR


def frek(midi):
    """Nomor nada MIDI -> frekuensi Hz (69 = A 440 Hz)."""
    return 440 * 2 ** ((midi - 69) / 12)


def lowpass(x, hz, orde=2):
    return sosfilt(butter(orde, hz, "low", fs=SR, output="sos"), x)


def highpass(x, hz, orde=2):
    return sosfilt(butter(orde, hz, "high", fs=SR, output="sos"), x)


def bandpass(x, bawah, atas):
    return sosfilt(butter(2, [bawah, atas], "band", fs=SR, output="sos"), x)


def taruh(trek, suara, detik, volume=1.0):
    """Tempel potongan `suara` ke `trek` mulai di `detik` tertentu."""
    i = int(round(detik * SR))
    if i < 0 or i >= len(trek):
        return
    j = min(len(trek), i + len(suara))
    trek[i:j] += volume * suara[: j - i]


def gergaji(f, durasi, detune=0.0):
    """Gelombang gergaji (saw). detune = dua saw sedikit beda nada biar 'tebal'."""
    t = waktu(durasi)
    x = 2 * ((t * f) % 1) - 1
    if detune:
        x = 0.5 * x + 0.5 * (2 * ((t * f * (1 + detune)) % 1) - 1)
    return x


def reverb(x, panjang=1.6, campur=0.25):
    """Gema sederhana: konvolusi dengan noise yang meluruh."""
    t = waktu(panjang)
    ir = lowpass(rng.standard_normal(len(t)) * np.exp(-t * 5 / panjang), 5000)
    ir /= np.sqrt(np.sum(ir ** 2))
    return x + campur * fftconvolve(x, ir)[: len(x)]


# ============================================================
# INSTRUMEN — semua suara dibuat dari rumus
# ============================================================
def kick(keras=False):
    """Sinus yang nadanya dijatuhkan cepat 155 Hz -> 45 Hz = 'dum!'."""
    t = waktu(0.45)
    f = 45 + 110 * np.exp(-t * 28)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (6 if keras else 8))
    klik = highpass(rng.standard_normal(len(t)), 2000) * np.exp(-t * 300) * 0.35
    return np.tanh((x + klik) * (1.6 if keras else 1.3))


def snare():
    """Noise acak + nada 185 Hz = 'tak!'."""
    t = waktu(0.3)
    noise = bandpass(rng.standard_normal(len(t)), 1200, 9000) * np.exp(-t * 18)
    nada = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 30)
    return 0.7 * noise + 0.6 * nada


def clap():
    """Tiga semburan noise beruntun = tepuk tangan."""
    t = waktu(0.35)
    env = np.zeros(len(t))
    for k, jeda in enumerate([0, 0.011, 0.022]):
        i = int(jeda * SR)
        env[i:] += np.exp(-t[: len(t) - i] * (90 if k < 2 else 14))
    return bandpass(rng.standard_normal(len(t)), 900, 5000) * env * 0.6


def hihat(terbuka=False):
    """Noise nada tinggi super pendek (atau agak panjang kalau terbuka)."""
    t = waktu(0.4 if terbuka else 0.06)
    return highpass(rng.standard_normal(len(t)), 7000, 4) * np.exp(-t * (9 if terbuka else 70))


def bass(midi, durasi):
    """Gergaji + sinus, diredupkan = bass yang tebal."""
    t = waktu(durasi)
    x = gergaji(frek(midi), durasi) * 0.6 + 0.6 * np.sin(2 * np.pi * frek(midi) * t)
    x = lowpass(x, 500)
    env = np.minimum(1, t / 0.005) * np.exp(-t * 3.0) * np.minimum(1, (durasi - t) / 0.02)
    return np.tanh(x * env * 1.5)


def pluck(midi, durasi=0.5):
    """Bunyi 'petik': gergaji dobel yang cepat meredup."""
    t = waktu(durasi)
    f = frek(midi)
    x = lowpass(gergaji(f, durasi, 0.006), 3500) * np.exp(-t * 9)
    x += 0.25 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 14)
    return x * np.minimum(1, t / 0.003)


def pad(nada_nada, durasi):
    """Akord panjang yang lembut di belakang."""
    t = waktu(durasi)
    x = sum(gergaji(frek(m), durasi, 0.008) for m in nada_nada)
    x = lowpass(x, 1800) / len(nada_nada)
    return x * np.minimum(1, t / 0.15) * np.minimum(1, (durasi - t) / 0.2)


def crash():
    t = waktu(2.5)
    return highpass(rng.standard_normal(len(t)), 4000) * np.exp(-t * 2.2)


def riser(durasi):
    """Noise yang nadanya makin tinggi & makin keras = 'siap-siap drop'."""
    t = waktu(durasi)
    x = rng.standard_normal(len(t))
    out = np.zeros(len(t))
    potong = 2048
    for i in range(0, len(t), potong):
        f = 300 + 9000 * (i / len(t)) ** 2
        out[i:i + potong] = bandpass(x[i:i + potong], f * 0.7, min(f * 1.3, 20000))
    return out * (t / t[-1]) ** 2


# ============================================================
# SUSUN LAGU
# ============================================================
def posisi(pola):
    return [i for i, c in enumerate(pola) if c == "x"]


def susun():
    n = int((JUMLAH_BAR * BAR + 3) * SR)
    trek = {k: np.zeros(n) for k in ["kick", "snare", "hat", "bass", "melodi", "pad", "fx"]}

    for b in range(JUMLAH_BAR):
        awal = b * BAR
        akord = AKORD[b % 4]
        drop = b >= DROP_MULAI
        bar_riser = b == DROP_MULAI - 1        # bar sebelum drop

        for i in range(16):
            t = awal + i * LANGKAH
            if bar_riser and i >= 12:          # hening sebentar sebelum drop
                continue
            if b >= MASUK["kick"] and POLA["kick"][i] == "x":
                taruh(trek["kick"], kick(drop), t, 2 if drop else 0.7)
            if b >= MASUK["snare"] and POLA["snare"][i] == "x":
                taruh(trek["snare"], snare(), t, 0.9)
                if drop:
                    taruh(trek["snare"], clap(), t, 0.7)
            if b >= MASUK["hat"]:
                if drop and i % 4 == 2:
                    taruh(trek["hat"], hihat(True), t, 0.12)
                elif POLA["hat"][i] == "x":
                    taruh(trek["hat"], hihat(), t, 0.32 if i % 2 == 0 else 0.18)
            if b >= MASUK["bass"] and POLA["bass"][i] == "x":
                p = posisi(POLA["bass"])
                k = p.index(i)
                berikut = p[k + 1] if k + 1 < len(p) else 16
                nada = BASS_AKAR[akord] + (12 if k == len(p) - 1 else 0)
                taruh(trek["bass"], bass(nada, (berikut - i) * LANGKAH * 0.95), t, 0.7)
            if b >= MASUK["melodi"] and POLA["melodi"][i] == "x":
                k = posisi(POLA["melodi"]).index(i)
                taruh(trek["melodi"], pluck(MELODI[akord][k]), t, 0.5)

        if drop:
            taruh(trek["pad"], pad(PAD[akord], BAR), awal, 0.35)
        if bar_riser:   # snare roll + riser
            for i in range(12):
                taruh(trek["snare"], snare(), awal + i * LANGKAH, 0.15 + 0.3 * i / 12)
            taruh(trek["fx"], riser(BAR), awal, 0.35)

    taruh(trek["fx"], crash(), DROP_MULAI * BAR, 0.3)
    # pukulan penutup
    akhir = JUMLAH_BAR * BAR
    taruh(trek["kick"], kick(True), akhir, 1.0)
    taruh(trek["fx"], crash(), akhir, 0.25)
    taruh(trek["pad"], pad(PAD["Am"], 2.0), akhir, 0.35)
    taruh(trek["melodi"], pluck(81, 1.5), akhir, 0.3)
    return trek, n


def sidechain(n):
    """Pad & bass 'mengecil' sebentar tiap kick = efek 'memompa'."""
    env = np.zeros(n)
    L = int(0.25 * SR)
    for b in range(MASUK["kick"], JUMLAH_BAR):
        for i in posisi(POLA["kick"]):
            j = int((b * BAR + i * LANGKAH) * SR)
            if j + L < n:
                env[j:j + L] = np.maximum(env[j:j + L], np.exp(-np.arange(L) / SR * 14))
    return env


def mixing(trek, n):
    duck = sidechain(n)
    trek["bass"] *= 1 - 0.35 * duck
    trek["pad"] *= 1 - 0.6 * duck
    trek["melodi"] = reverb(trek["melodi"], 1.4, 0.35)
    trek["snare"] = reverb(trek["snare"], 1.0, 0.15)
    trek["pad"] = reverb(trek["pad"], 2.0, 0.3)
    musik = sum(trek.values())
    musik[-int(1.5 * SR):] *= np.linspace(1, 0, int(1.5 * SR))   # fade out
    musik = np.tanh(musik * 1.1)                                 # saturasi ringan
    return musik / np.max(np.abs(musik)) * 0.89


def simpan_wav(x, nama):
    with wave.open(nama, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    print(f"Merakit beat: {BPM} BPM, {JUMLAH_BAR} bar...")
    trek, n = susun()
    hasil = mixing(trek, n)
    simpan_wav(hasil, NAMA_FILE)
    print(f"Selesai! Putar file '{NAMA_FILE}' ({len(hasil) / SR:.1f} detik)")
