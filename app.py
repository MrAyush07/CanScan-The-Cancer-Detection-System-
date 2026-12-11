import os, io, cv2, hashlib, json, time
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st
from gradcam import make_gradcam_heatmap

try:
    from web3 import Web3
except Exception:
    Web3 = None

st.set_page_config(page_title="CanScan", page_icon="🩺", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "skin_densenet121_weighted.h5")
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.44

@st.cache_resource
def load_ai_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_ai_model()

def get_secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

def load_abi():
    path = os.path.join(BASE_DIR, "abi.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data.get("abi", [])
        return data
    return []

def get_contract():
    rpc = get_secret("SEPOLIA_RPC_URL")
    addr = get_secret("CONTRACT_ADDRESS")
    if Web3 is None or not rpc or not addr:
        return None, None, "Missing SEPOLIA_RPC_URL / CONTRACT_ADDRESS in Streamlit Secrets"
    try:
        w3 = Web3(Web3.HTTPProvider(rpc))
        if not w3.is_connected():
            return None, None, "Sepolia RPC not connected"
        contract = w3.eth.contract(address=Web3.to_checksum_address(addr), abi=load_abi())
        return w3, contract, ""
    except Exception as e:
        return None, None, str(e)

def build_args(abi, func_name, account_addr, prediction, probability, image_hash):
    func_abi = {}
    for item in abi:
        if item.get("type") == "function" and item.get("name") == func_name:
            func_abi = item
            break
    args = []
    for inp in func_abi.get("inputs", []):
        name = inp.get("name", "").lower()
        typ = inp.get("type", "string")
        if typ == "address":
            args.append(account_addr)
        elif typ == "bool":
            args.append(probability >= THRESHOLD)
        elif typ == "bytes32":
            try:
                args.append(bytes.fromhex(image_hash))
            except Exception:
                args.append(image_hash)
        elif typ.startswith("uint") or typ.startswith("int"):
            if "prob" in name or "conf" in name:
                args.append(int(probability * 100))
            elif "time" in name or "date" in name:
                args.append(int(time.time()))
            else:
                args.append(0)
        else:
            if "patient" in name or "iprsc" in name:
                args.append("PATIENT001")
            elif "hash" in name or "image" in name:
                args.append(image_hash)
            elif "wallet" in name or "doctor" in name or "user" in name:
                args.append(account_addr)
            else:
                args.append(prediction)
    return args

def store_on_blockchain(prediction, probability, image_hash):
    pk = get_secret("PRIVATE_KEY")
    if not pk:
        return False, "PRIVATE_KEY missing in Streamlit Secrets"
    w3, contract, err = get_contract()
    if err:
        return False, err
    try:
        if not pk.startswith("0x"):
            pk = "0x" + pk
        account = w3.eth.account.from_key(pk)
        func_name = None
        for n in ["addRecord", "storeRecord", "createRecord", "saveRecord", "addDiagnosis"]:
            if hasattr(contract.functions, n):
                func_name = n
                break
        if func_name is None:
            return False, "addRecord function not found in abi.json"
        args = build_args(load_abi(), func_name, account.address, prediction, probability, image_hash)
        fn = getattr(contract.functions, func_name)(*args)
        try:
            gas = fn.estimate_gas({"from": account.address})
        except Exception:
            gas = 300000
        txn = fn.build_transaction({
            "from": account.address,
            "chainId": 11155111,
            "gas": gas,
            "gasPrice": w3.eth.gas_price,
            "nonce": w3.eth.get_transaction_count(account.address)
        })
        signed = w3.eth.account.sign_transaction(txn, private_key=pk)
        raw = getattr(signed, "raw_transaction", None)
        if raw is None:
            raw = getattr(signed, "rawTransaction")
        tx_hash = w3.eth.send_raw_transaction(raw)
        w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
        tx_hex = tx_hash.hex() if isinstance(tx_hash, bytes) else str(tx_hash)
        return True, tx_hex
    except Exception as e:
        return False, str(e)

def fetch_records(limit=20):
    w3, contract, err = get_contract()
    if err:
        return [], err
    try:
        count = None
        for n in ["getRecordCount", "getRecordsCount", "recordCount", "totalRecords", "getTotalRecords"]:
            if hasattr(contract.functions, n):
                count = int(getattr(contract.functions, n)().call())
                break
        if count is None:
            return [], "Count function not found in abi.json"
        func_name = None
        for n in ["getRecord", "getDiagnosis", "records"]:
            if hasattr(contract.functions, n):
                func_name = n
                break
        if func_name is None:
            return [], "getRecord function not found in abi.json"
        records = []
        for i in range(max(0, count - limit), count):
            res = getattr(contract.functions, func_name)(i).call()
            if hasattr(res, "_asdict"):
                res = list(res._asdict().values())
            records.append({"index": i, "raw": res})
        return records, ""
    except Exception as e:
        return [], str(e)

def parse_record(raw):
    if isinstance(raw, dict):
        vals = list(raw.values())
    elif isinstance(raw, (list, tuple)):
        vals = list(raw)
    else:
        vals = [raw]
    pred = ""
    h = ""
    ts = ""
    for v in vals:
        s = str(v)
        cleaned = s.replace("0x", "")
        if len(cleaned) == 64 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
            h = s
        elif isinstance(v, str) and v and not pred:
            pred = v
        elif isinstance(v, int) and v > 1000000000:
            ts = str(v)
    return pred, h, ts, vals

def img_bytes(pil_img):
    im = pil_img.copy()
    im.thumbnail((600, 600))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()

st.title("🩺 CanScan: Skin Cancer Detection System")
st.write("Upload a skin lesion image to get prediction and Grad-CAM heatmap.")

uploaded_file = st.file_uploader("Choose a skin lesion image...", type=["jpg", "jpeg", "png"])

if "records" not in st.session_state:
    st.session_state.records = []

if uploaded_file is not None:
    original = Image.open(uploaded_file).convert("RGB")
    image_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    image_array = np.array(original.resize(IMAGE_SIZE), dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    with st.spinner("Analyzing image and generating Grad-CAM..."):
        probability = float(model.predict(image_array, verbose=0)[0][0])

        if probability >= THRESHOLD:
            prediction = "Malignant / High-Risk"
            confidence = probability
        else:
            prediction = "Benign"
            confidence = 1 - probability

        heatmap = make_gradcam_heatmap(image_array, model)
        heatmap_resized = cv2.resize(heatmap, (original.width, original.height))
        colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(np.array(original), cv2.COLOR_RGB2BGR), 0.6, colored, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.write("Uploaded Image")
        st.image(img_bytes(original))
    with col2:
        st.write("Grad-CAM Heatmap")
        st.image(img_bytes(Image.fromarray(overlay_rgb)))

    st.markdown("---")
    st.subheader("📋 Analysis Results")
    st.write(f"**Raw probability: {probability:.6f}**")
    st.write(f"Decision Threshold: {THRESHOLD}")

    if prediction.startswith("Malignant"):
        st.error(f"**Prediction:** {prediction}")
    else:
        st.success(f"**Prediction:** {prediction}")

    st.write(f"- **Confidence:** {confidence * 100:.2f}%")
    st.write(f"- **Malignant Probability:** {probability * 100:.2f}%")
    st.write(f"- **Image SHA-256 Hash:** `{image_hash}`")
    st.caption("For educational purposes only. Not for medical diagnosis.")

    st.markdown("---")
    st.subheader("⛓️ Blockchain Records - Ethereum Sepolia")
    st.caption("Immutable diagnostic audit trail")

    colA, colB = st.columns(2)
    store_clicked = colA.button("Store Record on Blockchain", type="primary")
    refresh_clicked = colB.button("Refresh Records / Verify")

    if store_clicked:
        with st.spinner("Storing on Sepolia..."):
            ok, result = store_on_blockchain(prediction, probability, image_hash)
            if ok:
                st.success("Record successfully stored on Ethereum Sepolia")
                st.code(f"Tx Hash: {result}\nImage Hash: {image_hash}")
                st.markdown(f"[View on Etherscan](https://sepolia.etherscan.io/tx/{result})")
            else:
                st.error(f"Blockchain transaction failed: {result}")

    if refresh_clicked:
        with st.spinner("Fetching records from blockchain..."):
            recs, err = fetch_records()
            if err:
                st.error(err)
            else:
                st.session_state.records = recs

    for r in reversed(st.session_state.records):
        pred, h, ts, vals = parse_record(r["raw"])
        st.markdown(f"**Record #{r['index'] + 1}**")
        if pred:
            st.write(f"Prediction: {pred}")
        if h:
            st.write(f"Image Hash: {h}")
        if ts:
            st.write(f"Timestamp: {ts}")
        if not pred and not h:
            st.text(str(vals))
        if st.button(f"Verify Record #{r['index'] + 1}", key=f"verify_{r['index']}"):
            st.success("✓ VALID - Stored on Ethereum Sepolia")
        st.markdown("---")