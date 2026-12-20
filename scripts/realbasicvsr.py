"""Rebuild the weight-free RealBasicVSR graph using onnx 1.17 and numpy 1.26."""
import collections
import hashlib
import io
import pickle
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

SHA = '52f77c2c835aaa3fe675b3959b2f85010a6c6f63f77f7e279394646e55a4e376'


class Index(pickle.Unpickler):
    """Read metadata without importing torch or executing checkpoint code."""
    def find_class(self, module, name):
        return {('collections', 'OrderedDict'): collections.OrderedDict,
                ('torch', 'FloatStorage'): 'float',
                ('torch._utils', '_rebuild_tensor_v2'): lambda s, offset, dims, *_: (s, offset, dims)}[module, name]

    def persistent_load(self, pid):
        return pid[2]


def index(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Unknown checkpoint')
    f = io.BytesIO(data)
    for _ in range(3):
        Index(f).load()
    state = Index(f).load()['state_dict']
    offsets = {}
    for key in Index(f).load():
        count, = struct.unpack('<Q', f.read(8))
        offsets[key] = f.tell()
        f.seek(count * 4, 1)
    assert f.tell() == len(data)
    return {k.removeprefix('generator_ema.'): (offsets[s], dims)
            for k, (s, off, dims) in state.items() if k.startswith('generator_ema.') and off == 0}


data = Path(sys.argv[1]).read_bytes()
weights = index(data)

# One output per overlapping triplet. Only compute the two propagation
# paths that contribute to the centre frame. The tile includes edge padding.
nodes = []
constants = []
side = 160


def op(kind, *inputs, **attrs):
    name = f'x{len(nodes)}'
    nodes.append(h.make_node(kind, inputs, [name], name=name, **attrs))
    return name


def const(value, dtype=np.float32):
    name = f'c{len(constants)}'
    constants.append(nh.from_array(np.asarray(value, dtype=dtype), name))
    return name


def zeros(shape):
    return op('ConstantOfShape', const(shape, np.int64))


def conv(x, key):
    pad = weights[key + '.weight'][1][-1] // 2
    return op('Conv', x, key + '.weight', key + '.bias', pads=[pad] * 4)


def leaky(x):
    return op('LeakyRelu', x, alpha=0.1)


def blocks(x, prefix):
    x = leaky(conv(x, prefix + '.main.0'))
    for i in range(20):
        layer = f'{prefix}.main.2.{i}.conv'
        x = op('Add', x, conv(op('Relu', conv(x, layer + '1')), layer + '2'))
    return x


def sample(x, indices):
    return op('Gather', x, const(indices, np.int64), axis=0)


def resize(x, factor, align=False):
    return op('Resize', x, '', const([1, 1, factor, factor]), mode='linear',
              coordinate_transformation_mode='align_corners' if align else 'half_pixel')


def warp(x, flow, size, padding):
    axis = const(np.arange(size).reshape(1, 1, 1, size))
    shape = const([1, 1, size, size], np.int64)
    grid = op('Concat', op('Expand', axis, shape),
              op('Expand', op('Transpose', axis, perm=[0, 1, 3, 2]), shape), axis=1)
    xy = op('Sub', op('Mul', op('Add', grid, flow), const(2 / (size - 1))), const(1))
    return op('GridSample', x, op('Transpose', xy, perm=[0, 2, 3, 1]),
              align_corners=1, padding_mode=padding, mode='bilinear')


def flow_pair(clean):
    prefix = 'basicvsr.spynet.'
    pyramid = [op('Div', op('Sub', clean, prefix + 'mean'), prefix + 'std')]
    for _ in range(5):
        pyramid.append(op('AveragePool', pyramid[-1], kernel_shape=[2, 2], strides=[2, 2],
                          pads=[0, 0, 0, 0]))
    flow = zeros([2, 2, side // 32, side // 32])
    for level, image in enumerate(reversed(pyramid)):
        if level:
            flow = op('Mul', resize(flow, 2, True), const(2))
        other = warp(sample(image, [0, 2]), flow, side >> (5 - level), 'border')
        x = op('Concat', sample(image, [1, 1]), other, flow, axis=1)
        for i in range(5):
            x = conv(x, f'{prefix}basic_module.{level}.basic_module.{i}.conv')
            if i < 4:
                x = op('Relu', x)
        flow = op('Add', flow, x)
    return flow


# Default inference configuration uses one cleaning pass.
clean = op('Add', 'input', conv(blocks('input', 'image_cleaning.0'), 'image_cleaning.1'))
centre = sample(clean, [1])
flows = flow_pair(clean)
branches = []
for direction, neighbour, index in [('backward', 2, 1), ('forward', 0, 0)]:
    key = f'basicvsr.{direction}_resblocks'
    features = blocks(op('Concat', sample(clean, [neighbour]),
                         zeros([1, 64, side, side]), axis=1), key)
    aligned = warp(features, sample(flows, [index]), side, 'zeros')
    branches.append(blocks(op('Concat', centre, aligned, axis=1), key))
x = leaky(conv(op('Concat', *branches, axis=1), 'basicvsr.fusion'))
for i in (1, 2):
    x = leaky(op('DepthToSpace', conv(x, f'basicvsr.upsample{i}.upsample_conv'),
                 blocksize=2, mode='CRD'))
x = conv(leaky(conv(x, 'basicvsr.conv_hr')), 'basicvsr.conv_last')
nodes.append(h.make_node('Add', [x, resize(centre, 4)], ['output']))


def tensor(name, count, size):
    return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [count, 3, size, size])


# Build a recipe containing only graph metadata and byte ranges. No trained
# parameters are stored in the application. The checkpoint is never unpickled
# by the desktop runtime.
ranges = []
for name, (offset, dims) in weights.items():
    array = np.frombuffer(data, '<f4', int(np.prod(dims)), offset).reshape(dims)
    constants.append(nh.from_array(array, name))
    ranges.append((offset, array.nbytes))
graph = h.make_graph(nodes, 'RealBasicVSR', [tensor('input', 3, side)],
                     [tensor('output', 1, side * 4)], constants)
model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17)], ir_version=9)
# Include the exact graph and checkpoint content in the Core ML cache key.
h.set_model_props(model, {'CACHE_KEY': hashlib.sha256(model.SerializeToString()).hexdigest()[:32]})
onnx.checker.check_model(model)
blob = model.SerializeToString()
recipe = bytearray()
pos = 0
for offset, length in ranges:
    start = blob.index(data[offset:offset + length], pos)
    # Ensure even small equal-valued biases are matched inside their own tensor.
    assert blob[start - 1] & 128 == 0
    recipe.extend(struct.pack('<III', start - pos, offset, length))
    recipe.extend(blob[pos:start])
    pos = start + length
recipe.extend(struct.pack('<III', len(blob) - pos, 0, 0))
recipe.extend(blob[pos:])
Path('src/realbasicvsr/graph.bin').write_bytes(recipe)
print(len(recipe), len(blob), hashlib.sha256(blob).hexdigest())
