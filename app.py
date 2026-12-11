import os
import cv2
import hashlib
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st
from web3 import Web3

# -------------------------------------------------------------------------
# CONFIGURATION & PAGE SETUP
# -------------------------------------------------------------------------
st.set_page_config(
    page_title="CanScan - Blockchain Skin Cancer Detection",
    page_icon="🩺",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "skin_densenet121_weighted.h5")

IMAGE_SIZE = (224, 224)
THRESHOLD = 0.44

# -------------------------------------------------------------------------
# BLOCKCHAIN CONFIGURATION (Sepolia Testnet)
# -------------------------------------------------------------------------
# NOTE: In production, use st.secrets for keys!
SEPOLIA_RPC_URL = st.secrets.get("SEPOLIA_RPC_URL", "https://rpc.ankr.com/eth_sepolia")
CONTRACT_ADDRESS = st.secrets.get("CONTRACT_ADDRESS", "0xYourContractAddressHere")
ADMIN_PRIVATE_KEY = st.secrets.get("ADMIN_PRIVATE_KEY", "YourWalletPrivateKeyHere")
ADMIN_WALLET = st.secrets.get("ADMIN_WALLET", "YourWalletAddressHere")

# Smart Contract ABI (Replace with your actual contract ABI list)
CONTRACT_ABI = [
    {
        "inputs": [
            {"internalType": "string", "name": "prediction", "type": "string"},
            {"internalType": "string", "name": "imageHash", "type": "string"}
        ],
        "name": "addRecord",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [],
        "name": "getRecordsCount",
        "outputs": [{"internalType": "uint256", "name": "", "type": "uint256"}],
        "stateMutability": "view",
        "type": "function"
    }
]

def store_on_blockchain(prediction_text, image_hash):
    """Sends diagnosis record to Ethereum Sepolia Testnet"""
    try:
        w3 = Web3(Web3.HTTPProvider(SEPOLIA_RPC_URL))
        if not w3.is_connected():
            return False, "Failed to connect to Sepolia network."

        contract = w3.eth.contract(address=Web3.to_checksum_address(CONTRACT_ADDRESS), abi=CONTRACT_ABI)
        
        nonce = w3.eth.get_transaction_count(Web3.to_checksum_address(ADMIN_WALLET))
        
        # Build transaction
        txn = contract.functions.addRecord(prediction_text, image_hash).build_transaction({
            'chainId': 11155111, # Sepolia Chain ID
            'gas': 200000,
            'gasPrice': w3.to_wei('2', 'gwei'),
            'nonce': nonce,
        })

        # Sign and send transaction
        signed_txn = w3.eth.account.sign_transaction(txn, private_key=ADMIN_PRIVATE_KEY)
        tx_hash = w3.eth.send_raw_transaction(signed_txn.rawTransaction)
        
        # Wait for receipt
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)
        return True, receipt.transactionHash.hex()
    except Exception as e:
        return False, str(e)

def generate_image_hash(image_np):
    """Generates a secure SHA-256 hash of the image for blockchain validation"""
    _, encoded_img = cv2.imencode('.jpg', image_np)
    return hashlib.sha256(encoded_img.tobytes()).hexdigest()

# -------------------------------------------------------------------------
# LOAD AI MODEL (Cached)
# -------------------------------------------------------------------------
@st.cache_resource
def load_ai_model():
    return tf.keras.models.load_model(MODEL_PATH)

with st.spinner("Loading AI Model & Grad-CAM pipeline..."):
    model = load_ai_model()

# Import Grad-CAM function
from gradcam import make_gradcam_heatmap

# -------------------------------------------------------------------------
# UI INTERFACE
# -------------------------------------------------------------------------
st.title("🩺 CanScan: Blockchain-Secured Skin Cancer Detection")
st.write("Upload a skin lesion image for AI classification, Grad-CAM localization, and immutable blockchain auditing.")

uploaded_file = st.file_uploader("Choose a skin lesion image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    original = Image.open(uploaded_file).convert("RGB")

    # Preprocess for model
    image = original.resize(IMAGE_SIZE)
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    with st.spinner("Running DenseNet121 & Generating Grad-CAM..."):
        probability = float(model.predict(image_array, verbose=0)[0][0])

        if probability >= THRESHOLD:
            prediction = "Malignant / High-Risk"
            confidence = probability
        else:
            prediction = "Benign"
            confidence = 1 - probability

        # Generate Grad-CAM Heatmap
        heatmap = make_gradcam_heatmap(image_array, model)
        heatmap_resized = cv2.resize(heatmap, (original.width, original.height))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        original_array = cv2.cvtColor(np.array(original), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(original_array, 0.6, colored_heatmap, 0.4, 0)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    # Display Side-by-Side
    col1, col2 = st.columns(2)
    with col1:
        st.write("Uploaded Image")
        st.image(original)
    with col2:
        st.write("Grad-CAM Heatmap Explanation")
        overlay_pil = Image.fromarray(overlay_rgb)
        st.image(overlay_pil)

    st.markdown("---")
    st.subheader("📋 AI Analysis Results")
    
    if prediction == "Malignant / High-Risk":
        st.error(f"**Prediction:** {prediction}")
    else:
        st.success(f"**Prediction:** {prediction}")

    st.write(f"- **Confidence:** {confidence * 100:.2f}%")
    st.write(f"- **Malignant Probability:** {probability * 100:.2f}%")
    st.write(f"- **Decision Threshold:** {THRESHOLD}")

    # -------------------------------------------------------------------------
    # BLOCKCHAIN RECORDING SECTION
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("⛓️ Blockchain Audit Trail (Ethereum Sepolia)")
    
    if st.button("Record Diagnosis on Blockchain"):
        with st.spinner("Generating image hash and broadcasting to Ethereum Sepolia..."):
            img_hash = generate_image_hash(original_array)
            success, result = store_on_blockchain(prediction, img_hash)
            
            if success:
                st.success("✅ Record successfully stored on Ethereum Sepolia!")
                st.code(f"Transaction Hash: {result}\nImage SHA-256 Hash: {img_hash}", language="text")
            else:
                st.error(f"❌ Blockchain transaction failed: {result}")