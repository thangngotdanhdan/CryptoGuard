from fractions import Fraction

import rgcn_protocol_bounds as b
import torch

_U = Fraction(1, 2**24)
_ETA = Fraction(1, 2**150)
_MAX_FP32 = Fraction((2**24 - 1) * 2**104)


def _check_overflow(val):
    if val > _MAX_FP32:
        raise OverflowError("FP32 magnitude overflow")


def _max_abs_frac(tensor):
    if not torch.isfinite(tensor).all():
        raise ValueError("Non-finite tensor encountered")
    if tensor.numel() == 0:
        return Fraction(0)
    val = Fraction(float(tensor.abs().max().item()))
    _check_overflow(val)
    return val


def _linear_unbiased_weights(m_in, e_in, w_mag, ew, fan_in):
    e_out = b.dot_radius([m_in] * fan_in, [w_mag] * fan_in, [e_in] * fan_in, [ew] * fan_in)
    m_out = fan_in * m_in * w_mag + e_out
    _check_overflow(m_out)
    return m_out, e_out


def _linear_with_bias(m_in, e_in, linear):
    n = linear.in_features
    w_mag = _max_abs_frac(linear.weight)
    b_mag = _max_abs_frac(linear.bias)
    e_out = b.dot_radius(
        [m_in] * n + [Fraction(1)],
        [w_mag] * n + [b_mag],
        [e_in] * n + [Fraction(0)],
        [Fraction(0)] * (n + 1),
    )
    m_out = n * m_in * w_mag + b_mag + e_out
    _check_overflow(m_out)
    return m_out, e_out


def _add_pairs(p1, p2):
    m1, e1 = p1
    m2, e2 = p2
    e_out = b.add_radius(m1, m2, e1, e2)
    m_out = m1 + m2 + e_out
    _check_overflow(m_out)
    return m_out, e_out


def _mean_pair(m_in, e_in, d):
    if d == 0:
        return Fraction(0), Fraction(0)
    if d <= 4096:
        e_out = b.mean_radius([m_in] * d, [e_in] * d)
    else:
        g = b.gamma(d - 1)
        underflow = Fraction(d - 1) * _ETA / (Fraction(1) - Fraction(d - 1) * _U)
        sum_err = d * e_in + g * d * (m_in + e_in) + underflow
        _check_overflow(d * m_in + sum_err)
        e_out = sum_err / d + _U * (m_in + sum_err / d) + _ETA
    m_out = m_in + e_out
    _check_overflow(m_out)
    return m_out, e_out


def _effective_weight(layer, idx):
    mode = layer.mode
    if mode == "independent":
        lin = layer.rel_linears[idx]
        return _max_abs_frac(lin.weight), Fraction(0), lin.in_features
    if mode == "tied":
        lin = layer.shared_linear
        return _max_abs_frac(lin.weight), Fraction(0), lin.in_features
    if mode == "basis":
        if len(layer.bases) != 1:
            raise ValueError("Basis count must be 1")
        b0 = _max_abs_frac(layer.bases[0])
        c0 = _max_abs_frac(layer.basis_coeffs[idx, 0])
        ew = b.dot_radius([b0], [c0], [Fraction(0)], [Fraction(0)])
        w_eff = b0 * c0 + ew
        _check_overflow(w_eff)
        return w_eff, ew, layer.bases[0].shape[1]
    raise ValueError(f"Unsupported layer mode: {mode}")


def envelope(model, x, ei):
    h = {}
    for nt in model.reachable_input_types:
        m_x = _max_abs_frac(x[nt])
        h[nt] = _linear_with_bias(m_x, Fraction(0), model.input_projections[nt])

    max_degree = 0
    for layer in model.layers:
        acc = {}
        for nt in layer.dst_types:
            m_prev, e_prev = h[nt]
            rl = layer.root_linears[nt]
            root_pair = _linear_unbiased_weights(
                m_prev, e_prev, _max_abs_frac(rl.weight), Fraction(0), rl.in_features
            )
            b_nt = _max_abs_frac(layer.biases[nt])
            acc[nt] = _add_pairs(root_pair, (b_nt, Fraction(0)))

        for idx, et in enumerate(layer.edge_types):
            edge_index = ei[et]
            if edge_index.numel() == 0 or edge_index.shape[1] == 0:
                d = 0
            else:
                d = int(torch.bincount(edge_index[1].cpu()).max().item())
            if d > 2**24:
                raise OverflowError("Degree exceeds exact FP32 integer range")
            max_degree = max(max_degree, d)

            m_src, e_src = h[et[0]]
            m_mean, e_mean = _mean_pair(m_src, e_src, d)
            w_eff, ew_eff, fan_in = _effective_weight(layer, idx)
            rel_pair = _linear_unbiased_weights(m_mean, e_mean, w_eff, ew_eff, fan_in)
            dst = et[2]
            acc[dst] = _add_pairs(acc[dst], rel_pair)

        h = acc

    m_t, e_t = h[model.target_node_type]
    _, logit_radius = _linear_with_bias(m_t, e_t, model.classifier)
    return logit_radius, max_degree
