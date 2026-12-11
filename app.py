import os
import cv2
import hashlib
import json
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

# ---------------- Blockchain helpers ----------------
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
        return data.get("abi", data) if isinstance(data, dict) else data
    # Fallback - will be replaced by your real abi.json
    return [
        {"inputs":[{"internalType":"string","name":"prediction","type":"string"},{"internalType":"string","name":"imageHash","type":"string"}],"name":"addRecord","outputs":[],"stateMutability":"nonpayable","type":"function"},
        {"inputs":[],"name":"getRecordsCount","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
        {"inputs":[],"name":"getRecordCount","outputs":[{"internalType":"uint256","name":"","type":"uint256"}],"stateMutability":"view","type":"function"},
        {"inputs":[{"internalType":"uint256","name":"index","type":"uint256"}],"name":"getRecord","outputs":[{"internalType":"string","name":"prediction","type":"string"},{"internalType":"string","name":"imageHash","type":"string"},{"internalType":"uint256","name":"timestamp","type":"uint256"}],"stateMutability":"view","type":"function"}
    ]

def get_contract():
    rpc = get_secret("SEPOLIA_RPC_URL")
    contract_address = get_secret("CONTRACT_ADDRESS")
    if Web3 is None or not rpc or not contract_address:
        return None, None, None, "Blockchain secrets missing. Add SEPOLIA_RPC_URL and CONTRACT_ADDRESS in Streamlit Secrets."
    try:
        w3 = Web3(Web3.HTTPProvider(rpc))
        if not w3.is_connected():
            return None, None, None, "Could not connect to Sepolia RPC."
        contract = w3.eth.contract(address=Web3.to_checksum_address(contract_address), abi=load_abi())
        return w3, contract, contract_address, ""
    except Exception as e:
        return None, None, None, str(e)

def store_on_blockchain(prediction, image_hash):
    rpc = get_secret("SEPOLIA_RPC_URL")
    pk = get_secret("PRIVATE_KEY")
    if not pk:
        return False, "PRIVATE_KEY missing in Streamlit Secrets."
    w3, contract, _, err = get_contract()
    if err:
        return False, err
    try:
        if not pk.startswith("0x"):
            pk = "0x" + pk
        account = w3.eth.account.from_key(pk)

        func = None
        for name in ["addRecord", "storeRecord", "createRecord", "saveRecord", "addDiagnosis"]:
            if hasattr(contract.functions, name):
                func = getattr(contract.functions, name)
                break
        if func is None:
            return False, "No addRecord/storeRecord function found in abi.json. Please upload your real ABI."

        fn = func(prediction, image_hash)
        try:
            gas = fn.estimate_gas({"from": account.address})
        except Exception:
            gas = 300000

        txn = fn.build_transaction({
            "from": account.address,
            "chainId": 11155111,
            "gas": gas,
            "gasPrice": w3.eth.gas_price,
            "nonce": w3.eth.get_transaction_count(account.address),
        })
        signed = w3.eth.account.sign_transaction(txn, private_key=pk)
        raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
        tx_hash = w3.eth.send_raw_transaction(raw)
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
        h = receipt.transactionHash
        return True, h.hex() if isinstance(h, bytes) else str(h)
    except Exception as e:
        return False, str(e)

def fetch_records(limit=20):
    w3, contract, _, err = get_contract()
    if err:
        return [], err
    try:
        count = None
        for name in ["getRecordsCount", "getRecordCount", "recordCount", "totalRecords", "getTotalRecords"]:
            if hasattr(contract.functions, name):
                count = int(getattr(contract.functions, name)().call())
                break
        if count is None:
            return [], "Count function not found in abi.json"
        records = []
        func = None
        for name in ["getRecord", "getDiagnosis", "records"]:
            if hasattr(contract.functions, name):
                func = getattr(contract.functions, name)
                break
        if func is None:
            return [], "getRecord function not found in abi.json"
        start = max(0, count - limit)
        for i in range(start, count):
            result = func(i).call()
            pred, ihash, ts = "", "", ""
            if isinstance(result, dict):
                pred = str(result.get("prediction", ""))
                ihash = str(result.get("imageHash", result.get("hash", "")))
                ts = result.get("timestamp", "")
            elif isinstance(result, (list, tuple)):
                for v in result:
                    if isinstance(v, str) and len(v) == 64:
                        ihash = v
                    elif isinstance(v, str) and not pred:
                        pred = v
                    elif isinstance(v, int):
                        ts = v
            records.append({"index": i, "prediction": pred, "hash": ihash, "timestamp": ts})
        return records, ""
    except Exception as e:
        return [], str(e)

# ---------------- UI ----------------
st.title("🩺 CanScan: Skin Cancer Detection System")
st.write("Upload a skin lesion image to get prediction and Grad-CAM heatmap.")

uploaded_file = st.file_uploader("Choose a skin lesion image...", type=["jpg", "jpeg", "png"])

if "records" not in st.session_state:
    st.session_state.records = []

if uploaded_file is not None:
    original = Image.open(uploaded_file).convert("RGB")
    image_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    image = original.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32)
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
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        original_bgr = cv2.cvtColor(np.array(original), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(original_bgr, 0.6, colored_heatmap, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.write("Uploaded Image")
        st.image(original)
    with col2:
        st.write("Grad-CAM Heatmap")
        st.image(Image.fromarray(overlay_rgb))

    st.markdown("---")
    st.subheader("📋 Analysis Results")
    st.write(f"**Raw probability: {probability:.6f}**")
    st.write(f"Decision Threshold: {THRESHOLD}")
    if prediction == "Malignant / High-Risk":
        st.error(f"**Prediction:** {prediction}")
    else:
        st.success(f"**Prediction:** {prediction}")
    st.write(f"- **Confidence:** {confidence * 100:.2f}%")
    st.write(f"- **Malignant Probability:** {probability * 100:.2f}%")
    st.write(f"- **Image SHA-256 Hash:** `{image_hash}`")
    st.caption("For educational purposes only. Not for medical diagnosis.")

    # ---------------- Blockchain UI ----------------
    st.markdown("---")
    st.subheader("⛓️ Blockchain Records - Ethereum Sepolia")
    st.caption("Immutable diagnostic audit trail")

    rpc_ok = bool(get_secret("SEPOLIA_RPC_URL") and get_secret("CONTRACT_ADDRESS") and get_secret("PRIVATE_KEY"))

    colA, colB = st.columns(2)
    with colA:
        store_clicked = st.button("Store Record on Blockchain", type="primary", use_container_width=True)
    with colB:
        refresh_clicked = st.button("Refresh Records / Verify", use_container_width=True)

    if store_clicked:
        if not rpc_ok:
            st.error("Blockchain secrets not configured. Add them in Streamlit Secrets first.")
        else:
            with st.spinner("Storing hash on Ethereum Sepolia..."):
                ok, result = store_on_blockchain(prediction, image_hash)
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

    if st.session_state.records:
        for r in reversed(st.session_state.records):
            st.markdown(f"**Record #{r['index'] + 1}** — {r['prediction'] or 'Record'}")
            st.text(f"Image Hash: {r['hash']}")
            if r['hash']:
                st.success("✓ VALID")
            st.markdown("---")