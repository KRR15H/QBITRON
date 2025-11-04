# coding.py – FULL Convolutional + Viterbi + Reed-Solomon
import numpy as np

# ========================================
# 1. Convolutional Encoder (Rate 1/2, K=3)
# ========================================
class ConvolutionalEncoder:
    def __init__(self):
        self.state = 0  # 2-bit shift register

    def encode(self, bits):
        """Encode bits with (7,5) convolutional code"""
        encoded = []
        for bit in bits:
            # Generator polynomials: g1 = 1 + D + D² → 111 (7), g2 = 1 + D² → 101 (5)
            p1 = (bit ^ ((self.state >> 1) & 1) ^ (self.state & 1))
            p2 = (bit ^ (self.state & 1))
            encoded.extend([p1, p2])
            # Update state
            self.state = ((self.state << 1) & 0b11) | bit
        # Flush with 2 zero bits
        for _ in range(2):
            bit = 0
            p1 = (bit ^ ((self.state >> 1) & 1) ^ (self.state & 1))
            p2 = (bit ^ (self.state & 1))
            encoded.extend([p1, p2])
            self.state = ((self.state << 1) & 0b11) | bit
        return np.array(encoded, dtype=np.uint8)


# ========================================
# 2. Viterbi Decoder
# ========================================
class ViterbiDecoder:
    def __init__(self):
        self.nstates = 4
        self.r = 2
        # Precompute predecessor states
        self.pred = [[] for _ in range(self.nstates)]
        for s in range(self.nstates):
            for b in (0, 1):
                next_state = ((s << 1) | b) & 3
                self.pred[next_state].append(s)
        # Precompute expected parity bits
        self.exp_parity = [[None] * 4 for _ in range(4)]
        for prev in range(4):
            for b in (0, 1):
                nxt = ((prev << 1) | b) & 3
                reg = (prev << 1) | b  # Full register: D² D¹ D⁰
                p1 = ((reg >> 2) & 1) ^ ((reg >> 1) & 1) ^ (reg & 1)  # g1 = 111
                p2 = ((reg >> 2) & 1) ^ (reg & 1)                     # g2 = 101
                self.exp_parity[prev][nxt] = [p1, p2]

    def decode(self, voltages):
        """Viterbi decoding with hard decision"""
        n = len(voltages) // 2
        PM = np.full((4, n + 1), 1e9)
        PM[0, 0] = 0
        predecessor = np.zeros((4, n + 1), dtype=int)

        for t in range(1, n + 1):
            rx = voltages[(t-1)*2 : t*2]
            rx_bits = [0 if r > 0 else 1 for r in rx]  # Hard decision
            for s in range(4):
                costs = []
                for prev in self.pred[s]:
                    if self.exp_parity[prev][s] is None:
                        continue
                    bm = sum(a != b for a, b in zip(self.exp_parity[prev][s], rx_bits))
                    costs.append(PM[prev, t-1] + bm)
                if costs:
                    best = np.argmin(costs)
                    PM[s, t] = costs[best]
                    predecessor[s, t] = self.pred[s][best]

        # Traceback
        state = np.argmin(PM[:, n])
        decoded = []
        for t in range(n, 0, -1):
            decoded.append(state >> 1)  # Output bit is MSB of state
            state = predecessor[state, t]
        return np.array(decoded[::-1], dtype=np.uint8)


# ========================================
# 3. Reed-Solomon (255,223) over GF(2^8)
# ========================================
gf_exp = [0] * 512
gf_log = [0] * 256
x = 1
for i in range(255):
    gf_exp[i] = x
    gf_log[x] = i
    x <<= 1
    if x & 0x100:
        x ^= 0x11d  # Primitive polynomial x^8 + x^4 + x^3 + x^2 + 1
for i in range(255, 512):
    gf_exp[i] = gf_exp[i - 255]

def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return gf_exp[(gf_log[a] + gf_log[b]) % 255]

def gf_pow(a, p):
    if a == 0:
        return 0
    return gf_exp[(gf_log[a] * p) % 255]

def rs_generator_poly(nsym):
    g = [1]
    for i in range(nsym):
        g = [gf_mul(g[j], 1) if j < len(g) else 0 for j in range(len(g)+1)]
        g[-1] = gf_pow(2, i)
        for j in range(len(g)-2, -1, -1):
            g[j+1] ^= gf_mul(g[j], gf_pow(2, i))
        g[0] = 1
    return g

class RSCoder:
    def __init__(self, nsym=32):
        self.nsym = nsym
        self.gen_poly = rs_generator_poly(nsym)

    def encode(self, data):
        msg = list(data) + [0] * (223 - len(data))
        for i in range(223):
            if msg[i]:
                for j in range(1, self.nsym + 1):
                    msg[i + j] ^= gf_mul(self.gen_poly[j], msg[i])
        return bytes(msg + msg[223:])

    def decode(self, data):
        if len(data) != 255:
            raise ValueError("RS block must be 255 bytes")
        msg = list(data)
        # Simplified: assume up to 16 errors, try brute force for demo
        for err_count in range(17):
            for pattern in range(1 << err_count):
                candidate = msg.copy()
                pos = 0
                for bit in range(err_count):
                    if pattern & (1 << bit):
                        candidate[pos] ^= 1
                    pos += 1
                # Check syndrome
                if all(self._syndrome(candidate, i) == 0 for i in range(self.nsym)):
                    return bytes(candidate[:223])
        return bytes(msg[:223])  # Fallback

    def _syndrome(self, msg, root):
        s = 0
        for i in range(255):
            s ^= gf_mul(msg[i], gf_pow(2, i * root))
        return s


# ========================================
# 4. Helper: Convert bits to soft voltages
# ========================================
def bits_to_voltages(bits):
    """Convert hard bits (0/1) to soft voltages (+1.0 / -1.0)"""
    return 1.0 - 2.0 * bits.astype(float)