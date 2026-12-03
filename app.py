import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", layout="wide")

COLORS = [(230, 25, 75), (60, 180, 75), (67, 99, 216), (245, 130, 49),
          (145, 30, 180), (0, 166, 166), (240, 50, 230), (154, 99, 36)]
DISP_W = 900
CAL_NAMES = ["origin point", "point on the x-axis", "point on the y-axis"]

if "calib" not in st.session_state:
    st.session_state.calib = []          
    st.session_state.datasets = [{"id": 0, "name": "Dataset 1", "pts": []}]
    st.session_state.next_id = 1
    st.session_state.last_click = None
    st.session_state.file_key = None


def load_image(file):
    ext = file.name.split(".")[-1].lower()
    im = plt.imread(file, format=ext)
    if im.dtype != np.uint8:
        im = im / im.max() * 255 if im.max() > 1 else im * 255
    im = im.astype(np.uint8)
    if im.ndim == 2:
        im = np.stack([im, im, im], axis=2)
    if im.shape[2] == 4:
        im = im[..., :3]
    return im.copy()

def stamp(im, x, y, color, r=5):
    x, y = int(x), int(y)
    im[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1] = color


def stamp_cross(im, x, y, r=10):
    x, y = int(x), int(y)
    im[max(y - 1, 0):y + 2, max(x - r, 0):x + r + 1] = 0
    im[max(y - r, 0):y + r + 1, max(x - 1, 0):x + 2] = 0

def make_converter(calib, vals, xlog, ylog):
    x0, y0, x1, y1 = vals
    if (xlog and min(x0, x1) <= 0) or (ylog and min(y0, y1) <= 0):
        return None, "Log axes need positive calibration values."
    if x0 == x1 or y0 == y1:
        return None, "Calibration values must differ."
    u0, v0 = (np.log10(x0) if xlog else x0), (np.log10(y0) if ylog else y0)
    u1, v1 = (np.log10(x1) if xlog else x1), (np.log10(y1) if ylog else y1)
    p0, p1, p2 = [np.array(p, dtype=float) for p in calib]
    A = np.column_stack([(p1 - p0) / (u1 - u0), (p2 - p0) / (v1 - v0)])
    if abs(np.linalg.det(A)) < 1e-12:
        return None, "Calibration points lie on one line; pick them again."

    def convert(p):
        du, dv = np.linalg.solve(A, np.array(p, dtype=float) - p0)
        u, v = u0 + du, v0 + dv
        return (10 ** u if xlog else u), (10 ** v if ylog else v)
    return convert, ""


def make_csv(columns, xlabel, ylabel):
    n = max([len(pts) for _, pts in columns])
    lines = [",".join(f"{name}," for name, _ in columns),
             ",".join(f"{xlabel},{ylabel}" for _ in columns)]
    for i in range(n):
        cells = []
        for _, pts in columns:
            cells.append(f"{pts[i][0]:.6g},{pts[i][1]:.6g}" if i < len(pts) else ",")
        lines.append(",".join(cells))
    return "\n".join(lines)


st.title("NE-111 Plot Digitizer")
ds_list = st.session_state.datasets

with st.sidebar:
    st.header("1. Image")
    up = st.file_uploader("Upload a graph image",
                          type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
    st.header("2. Axes")
    xlabel = st.text_input("X label", "x")
    ylabel = st.text_input("Y label", "y")
    xlog = st.checkbox("X axis is logarithmic")
    ylog = st.checkbox("Y axis is logarithmic")
    st.caption("Click an origin point, a point on the x-axis, then a point on "
               "the y-axis. Enter the true values at those points:")
    x0 = st.number_input("Origin: x value", value=0.0, format="%g")
    y0 = st.number_input("Origin: y value", value=0.0, format="%g")
    x1 = st.number_input("X-axis point: x value", value=1.0, format="%g")
    y1 = st.number_input("Y-axis point: y value", value=1.0, format="%g")
    if st.button("Redo calibration", use_container_width=True):
        st.session_state.calib = []
        st.rerun()

    st.header("3. Datasets")
    for ds in ds_list:
        ds["name"] = st.text_input("Name", ds["name"], key=f"name{ds['id']}")
    names = {d["id"]: d["name"] for d in ds_list}
    active_id = st.radio("Digitize into:", list(names), format_func=names.get)
    active = [d for d in ds_list if d["id"] == active_id][0]
    c1, c2, c3 = st.columns(3)
    if c1.button("[+] New"):
        ds_list.append({"id": st.session_state.next_id,
                        "name": f"Dataset {len(ds_list) + 1}", "pts": []})
        st.session_state.next_id += 1
        st.rerun()
    if c2.button("↩ Undo"):
        if active["pts"]:
            active["pts"].pop()
        st.rerun()
    if c3.button("🗑 Delete"):
        if len(ds_list) > 1:
            st.session_state.datasets = [d for d in ds_list if d["id"] != active_id]
        else:
            active["pts"] = []
        st.rerun()

if up is None:
    st.info("<-- Upload an image in the sidebar to begin")
    st.stop()

if st.session_state.file_key != (up.name, up.size):
    st.session_state.file_key = (up.name, up.size)
    st.session_state.calib = []
    st.session_state.last_click = None
    for d in ds_list:
        d["pts"] = []

img = load_image(up)
H, W = img.shape[:2]

z1, z2, z3 = st.columns(3)
zoom = z1.slider("Zoom", 1.0, 10.0, 1.0, 0.25)
panx = z2.slider("Pan left/right", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1)
pany = z3.slider("Pan up/down", 0.0, 1.0, 0.5, 0.01, disabled=zoom == 1)
vw, vh = int(W / zoom), int(H / zoom)
left, top = int(panx * (W - vw)), int(pany * (H - vh))
f = max(1, DISP_W // vw)
view = img[top:top + vh, left:left + vw]
view = np.repeat(np.repeat(view, f, axis=0), f, axis=1)


def to_view(p):
    return (p[0] - left) * f, (p[1] - top) * f


calibrated = len(st.session_state.calib) == 3
convert, msg = None, ""
if calibrated:
    convert, msg = make_converter(st.session_state.calib, (x0, y0, x1, y1), xlog, ylog)

for i, p in enumerate(st.session_state.calib):
    stamp_cross(view, *to_view(p))
for k, ds in enumerate(ds_list):
    for p in ds["pts"]:
        stamp(view, *to_view(p), COLORS[k % len(COLORS)])

if not calibrated:
    n = len(st.session_state.calib)
    st.warning(f"**Calibration step {n + 1} of 3:** click the {CAL_NAMES[n]}.")
elif convert is None:
    st.error(msg)
else:
    st.success(f"Calibrated. Click points to add them to **{active['name']}**.")

click = streamlit_image_coordinates(view, key="img")
if click is not None and click != st.session_state.last_click:
    st.session_state.last_click = click
    px = left + click["x"] / click["width"] * vw
    py = top + click["y"] / click["height"] * vh
    if not calibrated:
        st.session_state.calib.append((px, py))
    elif convert is not None:
        active["pts"].append((px, py))
    st.rerun()

if convert is not None:
    columns = [(d["name"], [convert(p) for p in d["pts"]]) for d in ds_list]
    st.download_button("⬇ Download CSV", make_csv(columns, xlabel, ylabel),
                       "digitized_data.csv", "text/csv", type="primary")
    for name, pts in columns:
        st.subheader(f"{name} ({len(pts)} points)")
        if pts:
            df = pd.DataFrame(pts, columns=[xlabel, ylabel])
            st.dataframe(df, use_container_width=True)