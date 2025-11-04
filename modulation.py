# modulation.py
import numpy as np

def get_bits_per_symbol(mod):
    """Return bits per symbol for modulation type"""
    return {"BPSK": 1, "QPSK": 2, "16-QAM": 4}[mod]

def modulate(bits, mod):
    """Modulate bit sequence into symbols"""
    if mod == "BPSK":
        return 1 - 2 * bits.astype(float)  # 0 → +1, 1 → -1
    
    elif mod == "QPSK":
        symbols = np.zeros(len(bits)//2, dtype=complex)
        for i in range(0, len(bits), 2):
            b1, b2 = bits[i], bits[i+1]
            real = 1 - 2 * b1
            imag = 1 - 2 * b2
            symbols[i//2] = real + 1j * imag
        return symbols / np.sqrt(2)  # Normalize to unit energy
    
    elif mod == "16-QAM":
        symbols = np.zeros(len(bits)//4, dtype=complex)
        # Gray-coded 16-QAM constellation
        map16 = [
            -3-3j, -3-1j, -3+3j, -3+1j,
            -1-3j, -1-1j, -1+3j, -1+1j,
             3-3j,  3-1j,  3+3j,  3+1j,
             1-3j,  1-1j,  1+3j,  1+1j
        ]
        for i in range(0, len(bits), 4):
            idx = (bits[i] << 3) | (bits[i+1] << 2) | (bits[i+2] << 1) | bits[i+3]
            symbols[i//4] = map16[idx]
        return symbols / np.sqrt(10)  # Normalize to unit energy

def demodulate(symbols, mod):
    """Demodulate received symbols back to bits"""
    if mod == "BPSK":
        return (symbols.real < 0).astype(int)
    
    elif mod == "QPSK":
        real_bits = (symbols.real < 0).astype(int)
        imag_bits = (symbols.imag < 0).astype(int)
        return np.column_stack((real_bits, imag_bits)).flatten()
    
    elif mod == "16-QAM":
        scaled = symbols * np.sqrt(10)
        # Decision boundaries at -2, 0, +2
        real_levels = np.digitize(scaled.real, [-2, 0, 2]) - 1
        imag_levels = np.digitize(scaled.imag, [-2, 0, 2]) - 1
        
        # Map (real, imag) level to 4-bit index
        level_to_idx = {
            (-3,-3):0, (-3,-1):1, (-3,3):2, (-3,1):3,
            (-1,-3):4, (-1,-1):5, (-1,3):6, (-1,1):7,
            (3,-3):8,  (3,-1):9,  (3,3):10, (3,1):11,
            (1,-3):12, (1,-1):13, (1,3):14, (1,1):15
        }
        
        bits = []
        for r, i in zip(real_levels, imag_levels):
            idx = level_to_idx.get((r, i), 0)
            bits.extend([idx>>3 & 1, idx>>2 & 1, idx>>1 & 1, idx & 1])
        return np.array(bits, dtype=int)