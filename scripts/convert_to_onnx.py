"""Convert the Caffe colorization network to ONNX so it can run in the browser.

Weights are read through OpenCV (so the same preprocessing constants apply),
stored as float16 to halve the download, and cast back to float32 in-graph.
Usage: python scripts/convert_to_onnx.py [out.onnx]
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto as TP
from onnx import helper as h
from onnx import numpy_helper as nh

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web/static/model/colorizer.onnx"
M = ROOT / "model"

net = cv2.dnn.readNetFromCaffe(str(M / "colorization_deploy_v2.prototxt"),
                               str(M / "colorization_release_v2.caffemodel"))
blobs = lambda n: net.getLayer(net.getLayerId(n)).blobs

nodes, inits = [], []


def const(name, arr, half=False):
    """Store a weight; big conv kernels as fp16 + Cast to fp32."""
    if half:
        inits.append(nh.from_array(arr.astype(np.float16), name + "_h"))
        nodes.append(h.make_node("Cast", [name + "_h"], [name], to=TP.FLOAT))
    else:
        inits.append(nh.from_array(arr.astype(np.float32), name))


def conv(name, x, stride=1, pad=1, dil=1, transpose=False):
    w, b = blobs(name)
    const(name + "_w", w, half=True)
    const(name + "_b", b.reshape(-1))
    if transpose:
        nodes.append(h.make_node("ConvTranspose", [x, name + "_w", name + "_b"], [name],
                                 strides=[2, 2], pads=[1] * 4, kernel_shape=[4, 4]))
    else:
        k = w.shape[2]
        nodes.append(h.make_node("Conv", [x, name + "_w", name + "_b"], [name],
                                 strides=[stride] * 2, pads=[pad] * 4, dilations=[dil] * 2,
                                 kernel_shape=[k, k]))
    return name


def relu(x):
    nodes.append(h.make_node("Relu", [x], [x + "_r"]))
    return x + "_r"


def bn(name, x):
    mean, var, sf = blobs(name)
    sf = float(sf.reshape(-1)[0]) or 1.0
    c = mean.size
    for suffix, arr in (("s", np.ones(c)), ("o", np.zeros(c)),
                        ("m", mean.reshape(-1) / sf), ("v", var.reshape(-1) / sf)):
        const(f"{name}_{suffix}", arr.astype(np.float32))
    nodes.append(h.make_node("BatchNormalization",
                             [x, name + "_s", name + "_o", name + "_m", name + "_v"],
                             [name], epsilon=1e-5))
    return name


# (conv names, stride of last conv, dilation, has BN after)
x = "data_l"
blocks = [
    (["conv1_1", "conv1_2"], 1, [1, 2], 1, "conv1_2norm"),
    (["conv2_1", "conv2_2"], 1, [1, 2], 1, "conv2_2norm"),
    (["conv3_1", "conv3_2", "conv3_3"], 1, [1, 1, 2], 1, "conv3_3norm"),
    (["conv4_1", "conv4_2", "conv4_3"], 1, [1, 1, 1], 1, "conv4_3norm"),
    (["conv5_1", "conv5_2", "conv5_3"], 2, [1, 1, 1], 2, "conv5_3norm"),
    (["conv6_1", "conv6_2", "conv6_3"], 2, [1, 1, 1], 2, "conv6_3norm"),
    (["conv7_1", "conv7_2", "conv7_3"], 1, [1, 1, 1], 1, "conv7_3norm"),
]
for names, pad, strides, dil, norm in blocks:
    for n, s in zip(names, strides):
        x = relu(conv(n, x, stride=s, pad=max(1, dil), dil=dil))
    x = bn(norm, x)

x = relu(conv("conv8_1", x, transpose=True))
x = relu(conv("conv8_2", x))
x = relu(conv("conv8_3", x))
x = conv("conv8_313", x, pad=0)

const("rebal", np.array(2.606, np.float32))
nodes.append(h.make_node("Mul", [x, "rebal"], ["scaled"]))
nodes.append(h.make_node("Softmax", ["scaled"], ["probs"], axis=1))
centers = np.load(M / "pts_in_hull.npy").transpose().reshape(2, 313, 1, 1)
const("centers", centers, half=True)
nodes.append(h.make_node("Conv", ["probs", "centers"], ["ab"], kernel_shape=[1, 1]))

graph = h.make_graph(
    nodes, "colorizer",
    [h.make_tensor_value_info("data_l", TP.FLOAT, [1, 1, 224, 224])],
    [h.make_tensor_value_info("ab", TP.FLOAT, [1, 2, 56, 56])],
    initializer=inits)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print("saved", OUT, OUT.stat().st_size // 1_000_000, "MB")
