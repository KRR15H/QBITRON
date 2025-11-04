# channel.py – AWGN + Rayleigh Fading + BER
import numpy as np

def add_awgn(symbols, snr_db, bits_per_symbol):
    """
    Add Additive White Gaussian Noise (AWGN)
    snr_db: SNR per bit (Eb/N0)
    bits_per_symbol: 1 for BPSK, 2 for QPSK, 4 for 16-QAM
    """
    snr_linear = 10 ** (snr_db / 10.0)
    Es = np.mean(np.abs(symbols) ** 2)  # Symbol energy
    N0 = Es / (snr_linear * bits_per_symbol)  # Noise power spectral density
    sigma = np.sqrt(N0 / 2.0)
    noise = sigma * (np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols)))
    return symbols + noise


def add_rayleigh_fading(symbols, snr_db):
    """
    Apply Rayleigh flat fading + AWGN
    snr_db: Average SNR (after fading)
    """
    # Rayleigh fading coefficients (mean power = 1)
    h = (np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols))) / np.sqrt(2.0)
    
    # Average symbol energy
    Es = np.mean(np.abs(symbols) ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    N0 = Es / snr_linear
    
    # AWGN
    sigma = np.sqrt(N0 / 2.0)
    noise = sigma * (np.random.randn(len(symbols)) + 1j * np.random.randn(len(symbols)))
    
    # Faded signal + noise
    return h * symbols + noise


def calculate_ber(original_bits, received_bits):
    """Calculate Bit Error Rate (BER)"""
    if len(original_bits) == 0:
        return 0.0
    errors = np.sum(original_bits != received_bits)
    return errors / len(original_bits)