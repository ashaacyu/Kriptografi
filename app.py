"""PPO Direct AES S-Box 16x16 + Modified AES-128 Image Encryption (Streamlit).
Jalankan: streamlit run app.py
"""
import io
import zipfile
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title="PPO S-Box Generator", page_icon="🔐", layout="wide")

# =====================================================================
# AES S-Box standar + evaluasi kriptografi (dari notebook)
# =====================================================================
AES_SBOX = np.array([
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
], dtype=np.uint8)

PARITY8 = np.array([bin(i).count("1") % 2 for i in range(256)], dtype=np.uint8)

def fwht(vector):
    # Fast Walsh-Hadamard Transform untuk vektor panjang 256.
    a = np.asarray(vector, dtype=np.int32).copy()
    n = a.size
    h = 1
    while h < n:
        a = a.reshape(-1, 2*h)
        left = a[:, :h].copy()
        right = a[:, h:2*h].copy()
        a = np.concatenate((left + right, left - right), axis=1).reshape(-1)
        h *= 2
    return a

def check_bijectivity(sbox):
    s = np.asarray(sbox, dtype=np.uint8).reshape(-1)
    return s.size == 256 and np.unique(s).size == 256

def evaluate_sbox(sbox):
    s = np.asarray(sbox, dtype=np.uint8).reshape(-1)
    if s.size != 256:
        raise ValueError("S-Box harus memiliki 256 elemen.")
    if not check_bijectivity(s):
        raise ValueError("S-Box tidak bijektif: setiap output harus unik.")

    x = np.arange(256, dtype=np.uint16)

    # Nonlinearity dan LAT / LAP
    component_nls = []
    max_abs_lat = 0

    for output_mask in range(1, 256):
        component = PARITY8[np.bitwise_and(s, output_mask)]
        signs = 1 - 2 * component.astype(np.int32)
        walsh = fwht(signs)

        max_walsh_all = int(np.max(np.abs(walsh)))
        component_nls.append(128 - max_walsh_all // 2)

        # LAT dengan input mask a != 0 dan output mask b != 0
        max_for_b = int(np.max(np.abs(walsh[1:])))
        max_abs_lat = max(max_abs_lat, max_for_b)

    nonlinearity = int(min(component_nls))
    lap_bias = float(max_abs_lat / 512.0)
    max_linear_probability = float(0.5 + lap_bias)

    # SAC matrix
    sac_matrix = np.zeros((8, 8), dtype=np.float64)
    avalanche_by_input = []

    for input_bit in range(8):
        x_flipped = x ^ (1 << input_bit)
        avalanche = np.bitwise_xor(s, s[x_flipped.astype(np.int64)])
        avalanche_bits = ((avalanche[:, None] >> np.arange(8)) & 1).astype(np.float64)
        sac_matrix[input_bit, :] = avalanche_bits.mean(axis=0)
        avalanche_by_input.append(avalanche_bits)

    sac_mad = float(np.mean(np.abs(sac_matrix - 0.5)))

    # BIC-SAC: korelasi avalanche untuk seluruh pasangan output bit
    abs_correlations = []
    for input_bit in range(8):
        bits = avalanche_by_input[input_bit]
        for j in range(8):
            for k in range(j + 1, 8):
                xj = bits[:, j]
                xk = bits[:, k]
                if np.std(xj) < 1e-12 or np.std(xk) < 1e-12:
                    corr = 1.0
                else:
                    corr = float(np.corrcoef(xj, xk)[0, 1])
                    if not np.isfinite(corr):
                        corr = 1.0
                abs_correlations.append(abs(corr))

    bic_mean_abs_corr = float(np.mean(abs_correlations))
    bic_max_abs_corr = float(np.max(abs_correlations))

    # DDT dan DAP
    max_ddt_count = 0
    for input_difference in range(1, 256):
        x2 = x ^ input_difference
        differences = np.bitwise_xor(s, s[x2.astype(np.int64)])
        counts = np.bincount(differences.astype(np.int64), minlength=256)
        max_ddt_count = max(max_ddt_count, int(counts.max()))

    differential_uniformity = int(max_ddt_count)
    dap = float(max_ddt_count / 256.0)

    return {
        "bijective": True,
        "nonlinearity": nonlinearity,
        "sac_matrix": sac_matrix,
        "sac_mean": float(sac_matrix.mean()),
        "sac_mad": sac_mad,
        "bic_mean_abs_corr": bic_mean_abs_corr,
        "bic_max_abs_corr": bic_max_abs_corr,
        "differential_uniformity": differential_uniformity,
        "dap": dap,
        "max_abs_lat": int(max_abs_lat),
        "lap_bias": lap_bias,
        "max_linear_probability": max_linear_probability,
    }

def reward_from_metrics(m):
    q_nl = min(1.0, m["nonlinearity"] / 112.0)
    q_sac = max(0.0, 1.0 - 2.0 * m["sac_mad"])
    q_bic = max(0.0, 1.0 - m["bic_mean_abs_corr"])
    q_dap = min(1.0, 4.0 / m["differential_uniformity"])
    q_lap = max(0.0, 1.0 - 2.0 * m["lap_bias"])
    components = {
        "Q_NL": q_nl, "Q_SAC": q_sac, "Q_BIC": q_bic,
        "Q_DAP": q_dap, "Q_LAP": q_lap
    }
    return float(np.mean(list(components.values()))), components

def metric_summary(name, sbox):
    m = evaluate_sbox(sbox)
    score, parts = reward_from_metrics(m)
    return {
        "S-Box": name,
        "Bijective": m["bijective"],
        "Nonlinearity": m["nonlinearity"],
        "SAC mean": m["sac_mean"],
        "SAC MAD": m["sac_mad"],
        "BIC mean |corr|": m["bic_mean_abs_corr"],
        "BIC max |corr|": m["bic_max_abs_corr"],
        "DU": m["differential_uniformity"],
        "DAP": m["dap"],
        "max |LAT|": m["max_abs_lat"],
        "LAP bias": m["lap_bias"],
        "MLP": m["max_linear_probability"],
        "Reward score": score,
    }


# =====================================================================
# Modified AES-128 + CBC (dari notebook)
# =====================================================================
@lru_cache(maxsize=None)
def gf_mul(a, b):
    a, b = int(a), int(b)
    result = 0
    while b:
        if b & 1:
            result ^= a
        high = a & 0x80
        a = (a << 1) & 0xFF
        if high:
            a ^= 0x1B
        b >>= 1
    return result

def inverse_sbox(sbox):
    s = np.asarray(sbox, dtype=np.uint8).reshape(-1)
    if not check_bijectivity(s):
        raise ValueError("S-Box harus bijektif untuk membentuk inverse S-Box.")
    inv = np.zeros(256, dtype=np.uint8)
    inv[s.astype(np.int64)] = np.arange(256, dtype=np.uint8)
    return inv

def key_expansion_128(key, sbox):
    key = bytes(key)
    if len(key) != 16:
        raise ValueError("Key harus 16 byte (AES-128).")

    s = np.asarray(sbox, dtype=np.uint8)
    words = [list(key[4*i:4*i+4]) for i in range(4)]
    rcon = [0x00,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1B,0x36]

    for i in range(4, 44):
        temp = words[i-1].copy()
        if i % 4 == 0:
            temp = temp[1:] + temp[:1]
            temp = [int(s[v]) for v in temp]
            temp[0] ^= rcon[i // 4]
        words.append([words[i-4][j] ^ temp[j] for j in range(4)])

    round_keys = []
    for rnd in range(11):
        round_key = []
        for word in words[4*rnd:4*rnd+4]:
            round_key.extend(word)
        round_keys.append(bytes(round_key))
    return round_keys

def add_round_key(state, round_key):
    for r in range(4):
        for c in range(4):
            state[r][c] ^= round_key[4*c + r]

def sub_bytes(state, sbox):
    for r in range(4):
        for c in range(4):
            state[r][c] = int(sbox[state[r][c]])

def inv_sub_bytes(state, inv_sbox):
    for r in range(4):
        for c in range(4):
            state[r][c] = int(inv_sbox[state[r][c]])

def shift_rows(state):
    for r in range(1, 4):
        state[r] = state[r][r:] + state[r][:r]

def inv_shift_rows(state):
    for r in range(1, 4):
        state[r] = state[r][-r:] + state[r][:-r]

def mix_columns(state):
    for c in range(4):
        a0, a1, a2, a3 = [state[r][c] for r in range(4)]
        state[0][c] = gf_mul(a0,2) ^ gf_mul(a1,3) ^ a2 ^ a3
        state[1][c] = a0 ^ gf_mul(a1,2) ^ gf_mul(a2,3) ^ a3
        state[2][c] = a0 ^ a1 ^ gf_mul(a2,2) ^ gf_mul(a3,3)
        state[3][c] = gf_mul(a0,3) ^ a1 ^ a2 ^ gf_mul(a3,2)

def inv_mix_columns(state):
    for c in range(4):
        a0, a1, a2, a3 = [state[r][c] for r in range(4)]
        state[0][c] = gf_mul(a0,14) ^ gf_mul(a1,11) ^ gf_mul(a2,13) ^ gf_mul(a3,9)
        state[1][c] = gf_mul(a0,9)  ^ gf_mul(a1,14) ^ gf_mul(a2,11) ^ gf_mul(a3,13)
        state[2][c] = gf_mul(a0,13) ^ gf_mul(a1,9)  ^ gf_mul(a2,14) ^ gf_mul(a3,11)
        state[3][c] = gf_mul(a0,11) ^ gf_mul(a1,13) ^ gf_mul(a2,9)  ^ gf_mul(a3,14)

def aes_encrypt_block(block, round_keys, sbox):
    if len(block) != 16:
        raise ValueError("Blok harus 16 byte.")
    state = [[block[4*c + r] for c in range(4)] for r in range(4)]
    add_round_key(state, round_keys[0])

    for rnd in range(1, 10):
        sub_bytes(state, sbox)
        shift_rows(state)
        mix_columns(state)
        add_round_key(state, round_keys[rnd])

    sub_bytes(state, sbox)
    shift_rows(state)
    add_round_key(state, round_keys[10])
    return bytes(state[r][c] for c in range(4) for r in range(4))

def aes_decrypt_block(block, round_keys, sbox, inv_sbox=None):
    if len(block) != 16:
        raise ValueError("Blok harus 16 byte.")
    inv = inverse_sbox(sbox) if inv_sbox is None else inv_sbox
    state = [[block[4*c + r] for c in range(4)] for r in range(4)]
    add_round_key(state, round_keys[10])

    for rnd in range(9, 0, -1):
        inv_shift_rows(state)
        inv_sub_bytes(state, inv)
        add_round_key(state, round_keys[rnd])
        inv_mix_columns(state)

    inv_shift_rows(state)
    inv_sub_bytes(state, inv)
    add_round_key(state, round_keys[0])
    return bytes(state[r][c] for c in range(4) for r in range(4))

def cbc_encrypt(data, key, iv, sbox):
    data, iv = bytes(data), bytes(iv)
    if len(iv) != 16:
        raise ValueError("IV harus 16 byte.")
    if len(data) % 16 != 0:
        raise ValueError("Data harus kelipatan 16 byte; lakukan padding terlebih dahulu.")

    round_keys = key_expansion_128(key, sbox)
    previous = iv
    output = bytearray()

    for offset in range(0, len(data), 16):
        block = data[offset:offset+16]
        mixed = bytes(block[i] ^ previous[i] for i in range(16))
        encrypted = aes_encrypt_block(mixed, round_keys, sbox)
        output.extend(encrypted)
        previous = encrypted
    return bytes(output)

def cbc_decrypt(ciphertext, key, iv, sbox):
    ciphertext, iv = bytes(ciphertext), bytes(iv)
    if len(iv) != 16 or len(ciphertext) % 16 != 0:
        raise ValueError("IV harus 16 byte dan ciphertext kelipatan 16 byte.")

    round_keys = key_expansion_128(key, sbox)
    inv_sbox = inverse_sbox(sbox)
    previous = iv
    output = bytearray()

    for offset in range(0, len(ciphertext), 16):
        block = ciphertext[offset:offset+16]
        decrypted = aes_decrypt_block(block, round_keys, sbox, inv_sbox=inv_sbox)
        output.extend(bytes(decrypted[i] ^ previous[i] for i in range(16)))
        previous = block
    return bytes(output)


# =====================================================================
# Metrik citra (dari notebook)
# =====================================================================
def shannon_entropy(values):
    values = np.asarray(values, dtype=np.uint8).ravel()
    counts = np.bincount(values, minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))

def image_randomness_metrics(img):
    img = np.asarray(img, dtype=np.uint8)
    result = {
        "Entropy pooled": shannon_entropy(img),
        "Entropy R": shannon_entropy(img[:, :, 0]),
        "Entropy G": shannon_entropy(img[:, :, 1]),
        "Entropy B": shannon_entropy(img[:, :, 2]),
    }

    chi_values = []
    for channel in range(3):
        hist = np.bincount(img[:, :, channel].ravel(), minlength=256).astype(float)
        expected = hist.sum() / 256.0
        chi2 = np.sum((hist - expected) ** 2 / expected)
        chi_values.append(float(chi2))

    result["Chi-square R"] = chi_values[0]
    result["Chi-square G"] = chi_values[1]
    result["Chi-square B"] = chi_values[2]
    return result

def adjacent_difference_histogram(img):
    img = np.asarray(img, dtype=np.uint8).astype(np.int16)
    horizontal_abs_diff = np.abs(img[:, 1:, :] - img[:, :-1, :]).astype(np.uint8)
    hist = np.bincount(horizontal_abs_diff.ravel(), minlength=256)
    return hist / hist.sum()


def differential_image_metrics(cipher1, cipher2):
    a = np.frombuffer(cipher1, dtype=np.uint8)
    b = np.frombuffer(cipher2, dtype=np.uint8)
    if a.shape != b.shape:
        raise ValueError("Dua ciphertext harus memiliki panjang sama.")

    xor = np.bitwise_xor(a, b)
    bit_changes = np.unpackbits(xor).sum()

    mbcr = float(bit_changes / (8 * len(a)) * 100.0)
    npcr = float(np.mean(a != b) * 100.0)
    uaci = float(
        np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))) / 255.0 * 100.0
    )
    return {"MBCR (%)": mbcr, "NPCR (%)": npcr, "UACI (%)": uaci}

def flip_one_plaintext_bit(data, byte_index=0, bit_index=0):
    changed = bytearray(data)
    changed[byte_index] ^= (1 << bit_index)
    return bytes(changed)


# =====================================================================
# PPO: environment + training (dari notebook). Import berat dilakukan saat dipakai.
# =====================================================================
def train_and_generate(episodes, n_candidates, seed, on_progress):
    import random
    import gymnasium as gym
    import torch
    from gymnasium import spaces
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    from stable_baselines3.common.callbacks import BaseCallback

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    class SBoxConstructionEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.action_space = spaces.Discrete(256)
            self.observation_space = spaces.Box(0.0, 1.0, shape=(777,), dtype=np.float32)
            self.episode_scores = []
            self.reset()

        def _get_obs(self):
            assigned = np.zeros(256, dtype=np.float32)
            assigned[:self.t] = 1.0
            x_bits = ((min(self.t, 255) >> np.arange(8)) & 1).astype(np.float32)
            return np.concatenate([
                self.sbox.astype(np.float32) / 255.0, assigned,
                self.used_mask.astype(np.float32), x_bits,
                np.array([self.t / 256.0], dtype=np.float32),
            ]).astype(np.float32)

        def action_masks(self):
            return self.used_mask == 0

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.sbox = np.zeros(256, dtype=np.uint8)
            self.used_mask = np.zeros(256, dtype=np.uint8)
            self.t = 0
            return self._get_obs(), {}

        def step(self, action):
            action = int(np.asarray(action).item())
            if self.t >= 256:
                raise RuntimeError("Episode selesai. Panggil reset().")
            if action < 0 or action > 255 or self.used_mask[action] == 1:
                return self._get_obs(), -1.0, True, False, {"invalid_action": True}
            self.sbox[self.t] = action
            self.used_mask[action] = 1
            self.t += 1
            terminated = self.t == 256
            reward, info = 0.0, {}
            if terminated:
                score, parts = reward_from_metrics(evaluate_sbox(self.sbox))
                reward = 10.0 * score
                self.episode_scores.append(score)
                info = {"reward_components": parts, "reward_score": score}
            return self._get_obs(), reward, terminated, False, info

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 256 == 0:
                on_progress(min(self.num_timesteps // 256, episodes), episodes)
            return True

    base_env = SBoxConstructionEnv()
    model = MaskablePPO(
        "MlpPolicy", ActionMasker(base_env, lambda e: e.action_masks()),
        learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10,
        gamma=1.0, gae_lambda=0.99, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        seed=seed, verbose=0, device="cpu",
    )
    model.learn(total_timesteps=256 * episodes, callback=Progress())

    results = []
    for i in range(n_candidates):
        torch.manual_seed(seed + i)
        env = SBoxConstructionEnv()
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=False, action_masks=env.action_masks())
            obs, _, done, _, info = env.step(action)
        results.append((info["reward_score"], env.sbox.copy()))
    results.sort(key=lambda r: r[0], reverse=True)

    buf = io.BytesIO()
    model.save(buf)
    return {
        "sbox": results[0][1],
        "candidate_scores": [r[0] for r in results],
        "history": list(base_env.episode_scores),
        "model": buf.getvalue(),
    }


# =====================================================================
# File bawaan: taruh di folder yang sama dengan app.py
# =====================================================================
from pathlib import Path

DIR = Path(__file__).resolve().parent
SBOX_FILE = DIR / "ppo_sbox_16x16.npy"


def find_default_image():
    for p in sorted(DIR.iterdir()):
        if p.stem.lower().startswith(("mandrill", "baboon")) and "cipher" not in p.stem.lower() \
                and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            return p
    return None


@st.cache_data(show_spinner="Menghitung analisis S-Box...", max_entries=10)
def analyze_sbox(sbox_bytes):
    s = np.frombuffer(sbox_bytes, dtype=np.uint8)
    rng = np.random.RandomState(42)
    rows = [metric_summary("AES standard", AES_SBOX), metric_summary("PPO generated", s)]
    rows += [metric_summary(f"Random-{i+1}", rng.permutation(256).astype(np.uint8)) for i in range(5)]
    return evaluate_sbox(s), pd.DataFrame(rows)


@st.cache_data(show_spinner="Mengenkripsi citra (pertama kali bisa 1-2 menit)...", max_entries=6)
def run_experiment(sbox_bytes, img_bytes, key, iv, byte_index, bit_index):
    image = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
    raw = image.tobytes()
    padded = raw + b"\x00" * ((-len(raw)) % 16)
    changed = flip_one_plaintext_bit(padded, byte_index, bit_index)
    out = {"image": image, "encrypted": {}, "decrypted": {}}
    rows = []
    methods = {"AES standard": AES_SBOX, "PPO modified AES": np.frombuffer(sbox_bytes, dtype=np.uint8)}
    for name, sb in methods.items():
        ct = cbc_encrypt(padded, key, iv, sb)
        rec = cbc_decrypt(ct, key, iv, sb)[:len(raw)]
        if rec != raw:
            raise RuntimeError(f"Round-trip gagal untuk {name}")
        out["encrypted"][name] = np.frombuffer(ct[:len(raw)], dtype=np.uint8).reshape(image.shape)
        out["decrypted"][name] = np.frombuffer(rec, dtype=np.uint8).reshape(image.shape)
        rows.append({"Cipher": name, "Byte": byte_index, "Bit": bit_index,
                     **differential_image_metrics(ct, cbc_encrypt(changed, key, iv, sb))})
    imgs = {"Original": image, **out["encrypted"]}
    out["randomness"] = pd.DataFrame([{"Image": k, **image_randomness_metrics(v)} for k, v in imgs.items()])
    out["diff"] = pd.DataFrame(rows)
    return out


ss = st.session_state


def parse_sbox_file(f):
    if f.name.lower().endswith(".npy"):
        arr = np.load(f, allow_pickle=False).reshape(-1)
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("File .npy harus berisi bilangan bulat.")
    else:
        text = f.getvalue().decode("utf-8-sig").replace(",", " ").replace(";", " ")
        arr = np.array([int(t, 16) for t in text.split()])
    if arr.size != 256 or arr.min() < 0 or arr.max() > 255:
        raise ValueError("S-Box harus berisi 256 nilai dalam rentang 0-255.")
    if not check_bijectivity(arr):
        raise ValueError("S-Box tidak bijektif (ada nilai output yang dobel).")
    return arr.astype(np.uint8)


def current_sbox():
    if "sbox" in ss:
        return ss.sbox, ss.source
    if SBOX_FILE.exists():
        with open(SBOX_FILE, "rb") as fh:
            return parse_sbox_file(fh), "S-Box PPO bawaan"
    return None, None


def current_image():
    if "img" in ss:
        return ss.img
    p = find_default_image()
    return (p.read_bytes(), p.name) if p else (None, None)


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def png_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG")
    return b.getvalue()


def hero(tag, title, text):
    st.markdown(f'<div class="hero"><div class="tag">{tag}</div><h1>{title}</h1><p>{text}</p></div>',
                unsafe_allow_html=True)


def cards(items):
    for col, (label, value, note) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                     f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


st.markdown("""<style>
.hero {background:linear-gradient(120deg,#0f172a 0%,#1e3a5f 60%,#1e40af 100%);border-radius:18px;
       padding:30px 32px;margin:8px 0 22px 0;}
.hero .tag {color:#93c5fd;font-family:monospace;letter-spacing:3px;font-size:13px;margin-bottom:14px;}
.hero h1 {color:#fff !important;font-size:30px;padding:0 0 14px 0;}
.hero p {color:#e2e8f0;margin:0;}
.card {background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:20px;min-height:165px;
       box-shadow:0 1px 4px rgba(15,23,42,.06);margin-bottom:14px;}
.card .label {color:#64748b;font-size:12px;font-weight:600;letter-spacing:1px;text-transform:uppercase;}
.card .value {color:#0f172a;font-family:monospace;font-size:29px;font-weight:700;margin:12px 0 8px;}
.card .note {color:#475569;font-size:13px;}
div[role=radiogroup] {gap:6px;}
.st-key-nav div[role=radiogroup] {background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:8px;
       width:fit-content;box-shadow:0 1px 4px rgba(15,23,42,.06);}
.st-key-nav div[role=radiogroup] label {padding:10px 16px;border-radius:8px;margin:0;}
.st-key-nav div[role=radiogroup] label p {color:#334155;}
.st-key-nav div[role=radiogroup] label:has(input:checked) {background:#1e3a5f;}
.st-key-nav div[role=radiogroup] label:has(input:checked) p {color:#fff;font-weight:600;}
</style>""", unsafe_allow_html=True)

page = st.radio("Menu", ["Beranda", "Buat S-Box", "Cek S-Box", "Enkripsi", "Analisis"],
                horizontal=True, label_visibility="collapsed", key="nav")

sbox, source = current_sbox()
img_bytes, img_name = current_image()
DEFAULT_KEY = "000102030405060708090A0B0C0D0E0F"
DEFAULT_IV = "0F0E0D0C0B0A09080706050403020100"
ss.setdefault("params", (bytes.fromhex(DEFAULT_KEY), bytes.fromhex(DEFAULT_IV), 0, 0))


def need_sbox():
    if sbox is None:
        st.warning("File `ppo_sbox_16x16.npy` belum ada di folder app. Taruh file itu di sebelah `app.py`, "
                   "atau buat / upload S-Box di menu **Buat S-Box**.")
        return False
    return True


def experiment():
    if not need_sbox():
        return None
    if img_bytes is None:
        st.warning("Gambar Mandrill belum ada di folder app. Taruh `mandrill.png` di sebelah `app.py`, "
                   "atau upload gambar di menu **Enkripsi**.")
        return None
    key, iv, byte_i, bit_i = ss.params
    try:
        return run_experiment(sbox.tobytes(), img_bytes, key, iv, byte_i, bit_i)
    except Exception as ex:
        st.error(f"Gagal memproses gambar: {ex}")
        return None


if page == "Beranda":
    hero("CRYPTOGRAPHY PROJECT", "PPO-SBox: S-Box AES Berbasis Reinforcement Learning &amp; Enkripsi Gambar",
         "Aplikasi ini memakai Maskable PPO untuk membangun S-Box 16×16, mengukur kekuatannya, "
         "lalu mengujinya untuk enkripsi dan dekripsi gambar Mandrill.")
    if need_sbox():
        m, _ = analyze_sbox(sbox.tobytes())
        cards([("Nonlinearity", m["nonlinearity"], "AES standar = 112"),
               ("SAC mean", f"{m['sac_mean']:.4f}", "Ideal mendekati 0,5"),
               ("DAP", f"{m['dap']:.4f}", "Makin kecil makin baik (AES = 0,0156)"),
               ("LAP bias", f"{m['lap_bias']:.4f}", "Makin kecil makin baik (AES = 0,0625)")])
    a, b, c = st.columns(3)
    for col, t, d in [(a, "1. Direct Construction", "Agen PPO memilih output S-Box satu per satu. Action masking menjamin S-Box bijektif."),
                      (b, "2. Evaluasi Kriptografi", "Nonlinearity, SAC, BIC-SAC, DAP, dan LAP, dibandingkan dengan AES dan S-Box acak."),
                      (c, "3. Modified AES-128", "S-Box dipasang ke AES-128 mode CBC, lalu diuji dengan entropy, histogram, MBCR, NPCR, dan UACI.")]:
        with col.container(border=True):
            st.subheader(t)
            st.write(d)

elif page == "Buat S-Box":
    hero("TAHAP 1", "Buat atau Muat S-Box", "Training PPO langsung di sini, atau upload S-Box hasil training di Colab.")
    if source:
        st.success(f"S-Box aktif: {source}")
    mode = st.radio("Sumber S-Box", ["Upload S-Box", "Training PPO"], horizontal=True)
    if mode == "Training PPO":
        c1, c2, c3 = st.columns(3)
        episodes = c1.number_input("Jumlah episode", 10, 20000, 100, step=50)
        n_cand = c2.number_input("Jumlah kandidat", 1, 100, 10)
        seed = c3.number_input("Seed", 0, 999999, 42)
        if st.button("Mulai training", type="primary"):
            bar = st.progress(0.0, text="Menyiapkan PPO...")
            res = train_and_generate(int(episodes), int(n_cand), int(seed),
                                     lambda d, t: bar.progress(d / t, text=f"Episode {d}/{t}"))
            ss.sbox, ss.source = res["sbox"], f"PPO ({episodes} episode, seed {seed})"
            ss.history, ss.model = res["history"], res["model"]
            st.rerun()
    else:
        up = st.file_uploader("File .npy atau .csv hex", type=["npy", "csv", "txt"])
        if up is not None and st.button("Gunakan S-Box ini", type="primary"):
            try:
                loaded = parse_sbox_file(up)
            except Exception as ex:
                st.error(f"Gagal membaca S-Box: {ex}")
            else:
                for k in ["history", "model"]:
                    ss.pop(k, None)
                ss.sbox, ss.source = loaded, up.name
                st.rerun()
    if "sbox" in ss and SBOX_FILE.exists() and st.button("Kembali ke S-Box bawaan"):
        for k in ["sbox", "source", "history", "model"]:
            ss.pop(k, None)
        st.rerun()
    if ss.get("history"):
        st.subheader("Reward score per episode")
        st.line_chart(pd.DataFrame({"Reward score": ss.history}))
        st.download_button("Download model PPO (.zip)", ss.model, "ppo_direct_sbox.zip")

elif page == "Cek S-Box":
    hero("TAHAP 2", "Analisis Kekuatan S-Box", "Metrik kriptografi S-Box PPO dibandingkan dengan AES standar dan S-Box acak.")
    if need_sbox():
        m, comp = analyze_sbox(sbox.tobytes())
        cards([("Nonlinearity", m["nonlinearity"], "Bijective: ya"),
               ("BIC mean |corr|", f"{m['bic_mean_abs_corr']:.4f}", "Ideal mendekati 0"),
               ("Differential uniformity", m["differential_uniformity"], f"DAP = {m['dap']:.4f}"),
               ("Max |LAT|", m["max_abs_lat"], f"LAP bias = {m['lap_bias']:.4f}")])
        st.subheader("Perbandingan dengan baseline")
        st.dataframe(comp.round(6), hide_index=True)
        left, right = st.columns([1.15, 1])
        with left:
            st.subheader("S-Box 16×16")
            g = sbox.reshape(16, 16)
            hx = list("0123456789ABCDEF")
            fig, ax = plt.subplots(figsize=(7, 6))
            im = ax.imshow(g, cmap="viridis")
            ax.set_xticks(range(16), hx); ax.set_yticks(range(16), hx)
            for r in range(16):
                for c in range(16):
                    ax.text(c, r, f"{g[r,c]:02X}", ha="center", va="center", color="white", fontsize=7)
            fig.colorbar(im); fig.tight_layout(); show_fig(fig)
        with right:
            st.subheader("SAC Matrix")
            fig, ax = plt.subplots(figsize=(6, 5.4))
            im = ax.imshow(m["sac_matrix"], vmin=0, vmax=1, cmap="coolwarm")
            ax.set_xlabel("Output bit"); ax.set_ylabel("Input bit")
            for i in range(8):
                for j in range(8):
                    ax.text(j, i, f"{m['sac_matrix'][i,j]:.2f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im); fig.tight_layout(); show_fig(fig)
        b = io.BytesIO(); np.save(b, sbox)
        d1, d2 = st.columns(2)
        d1.download_button("Download S-Box (.npy)", b.getvalue(), "ppo_sbox_16x16.npy")
        d2.download_button("Download perbandingan (.csv)", comp.to_csv(index=False), "comparison_metrics.csv")

elif page == "Enkripsi":
    hero("TAHAP 3", "Enkripsi &amp; Dekripsi Gambar", "Gambar dienkripsi dengan AES standar dan Modified AES PPO (CBC), lalu didekripsi kembali.")
    with st.expander("Coba gambar, key, atau IV lain"):
        with st.form("enc_form"):
            up = st.file_uploader("Gambar (kosongkan untuk tetap memakai gambar sekarang)",
                                  type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
            k_hex = st.text_input("Key (32 karakter hex)", ss.params[0].hex().upper())
            v_hex = st.text_input("IV (32 karakter hex)", ss.params[1].hex().upper())
            if st.form_submit_button("Jalankan", type="primary"):
                try:
                    k, v = bytes.fromhex(k_hex), bytes.fromhex(v_hex)
                    if len(k) != 16 or len(v) != 16:
                        raise ValueError
                except ValueError:
                    st.error("Key dan IV masing-masing harus 32 karakter hex.")
                else:
                    if up is not None:
                        ss.img = (up.getvalue(), up.name)
                    ss.params = (k, v, 0, 0)
                    st.rerun()
        if "img" in ss and find_default_image() and st.button("Kembali ke Mandrill bawaan"):
            del ss["img"]
            ss.params = (ss.params[0], ss.params[1], 0, 0)
            st.rerun()
    e = experiment()
    if e:
        st.caption(f"Gambar aktif: {img_name} | S-Box: {source} | Mode: CBC")
        st.success("Semua round-trip enkripsi/dekripsi PASS.")
        for name, f in [("AES standard", "mandrill_cipher_aes.png"), ("PPO modified AES", "mandrill_cipher_ppo.png")]:
            st.subheader(name)
            a, b, c = st.columns(3)
            a.image(e["image"], caption="Original")
            b.image(e["encrypted"][name], caption="Terenkripsi")
            c.image(e["decrypted"][name], caption="Hasil dekripsi")
            st.download_button(f"Download {f}", png_bytes(e["encrypted"][name]), f)

else:
    hero("TAHAP 4", "Analisis Hasil Enkripsi", "Mengukur keacakan gambar terenkripsi (entropy, histogram, chi-square) "
         "dan sensitivitasnya terhadap perubahan 1 bit (MBCR, NPCR, UACI).")
    e = experiment()
    if e:
        st.caption(f"Gambar aktif: {img_name} | S-Box: {source} | Mode: CBC")
        t1, t2 = st.tabs(["Keacakan & Histogram", "Tes Ubah 1 Bit (MBCR, NPCR & UACI)"])
        with t1:
            r = e["randomness"].set_index("Image").loc["PPO modified AES"]
            cards([("Entropy (PPO)", f"{r['Entropy pooled']:.4f}", "Ideal mendekati 8"),
                   ("Chi-square R", f"{r['Chi-square R']:.1f}", "Batas uniform ≈ 293,25 (α = 0,05)"),
                   ("Chi-square G", f"{r['Chi-square G']:.1f}", "Batas uniform ≈ 293,25 (α = 0,05)"),
                   ("Chi-square B", f"{r['Chi-square B']:.1f}", "Batas uniform ≈ 293,25 (α = 0,05)")])
            st.dataframe(e["randomness"].round(6), hide_index=True)
            imgs = {"Original": e["image"], **e["encrypted"]}
            st.subheader("Histogram RGB")
            fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
            for ax, (k, v) in zip(axes, imgs.items()):
                for ch, color in enumerate(["red", "green", "blue"]):
                    ax.plot(np.bincount(v[:, :, ch].ravel(), minlength=256), color=color, alpha=.7, linewidth=.9)
                ax.set_title(k)
            fig.tight_layout(); show_fig(fig)
            st.subheader("Adjacent-pixel absolute-difference histogram")
            fig, ax = plt.subplots(figsize=(10, 4.2))
            for k, v in imgs.items():
                ax.plot(adjacent_difference_histogram(v), label=k, alpha=.85)
            ax.set_xlabel("Absolute difference"); ax.set_ylabel("Probability"); ax.legend()
            fig.tight_layout(); show_fig(fig)
            st.download_button("Download hasil (.csv)", e["randomness"].to_csv(index=False), "randomness_metrics.csv")
        with t2:
            d = e["diff"].set_index("Cipher").loc["PPO modified AES"]
            cards([("MBCR (PPO)", f"{d['MBCR (%)']:.4f}%", "Acuan ≈ 50%"),
                   ("NPCR (PPO)", f"{d['NPCR (%)']:.4f}%", "Acuan ≈ 99,6094%"),
                   ("UACI (PPO)", f"{d['UACI (%)']:.4f}%", "Acuan ≈ 33,4635%")])
            st.dataframe(e["diff"].round(6), hide_index=True)
            st.download_button("Download hasil (.csv)", e["diff"].to_csv(index=False), "differential_metrics.csv")
            with st.expander("Coba ubah bit di posisi lain"):
                with st.form("diff_form"):
                    bi = st.number_input("Posisi byte", 0, e["image"].size - 1, min(ss.params[2], e["image"].size - 1))
                    bt = st.selectbox("Posisi bit (0 = LSB)", list(range(8)), index=ss.params[3])
                    if st.form_submit_button("Hitung ulang", type="primary"):
                        ss.params = (ss.params[0], ss.params[1], int(bi), int(bt))
                        st.rerun()
