import streamlit as st
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from email.mime.application import MIMEApplication 
from PIL import Image
import io
import torch
from torchvision import transforms
import google.generativeai as genai
import numpy as np
import cv2
from fpdf import FPDF
import os
from dotenv import load_dotenv
import requests
import base64
from io import BytesIO

# Import the model architecture from your model.py file
from model import ViT_UNet

# --- App Configuration ---
st.set_page_config(page_title="Brain Tumor Analysis", layout="wide")
st.title("🧠 Automated Tumour Delineation System")
st.markdown("Upload a brain MRI, and the AI will segment the tumor, generate a report, and email it to you.")

load_dotenv("credentials.env")
# --- Load Credentials from Secrets ---
try:
    SENDER_EMAIL = os.getenv("sender_email")
    SENDER_PASSWORD = os.getenv("sender_password")
    GEMINI_API_KEY = os.getenv("gemini_api_key")
    NVIDIA_API_KEY = os.getenv("nvidia_api_key")
    genai.configure(api_key=GEMINI_API_KEY)
except (FileNotFoundError, KeyError):
    st.error("ERROR: Credentials not found. Please set up your secrets.env file.")
    st.stop()


# --- PDF Generation ---
def generate_pdf(name, age, gender, report_text, original_image, overlay_image):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="Brain Tumor Analysis Report", ln=True, align='C')
    pdf.ln(10)

    # Patient Details
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(95, 10, txt=f"Patient Name: {name}", ln=False)
    pdf.cell(95, 10, txt=f"Age: {age}", ln=True, align='R')
    pdf.cell(95, 10, txt=f"Gender: {gender}", ln=True)
    pdf.ln(5)

    # Add Images
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, txt="Imaging Results", ln=True)

    original_image.save("temp_original.png")
    overlay_image.save("temp_overlay.png")

    pdf.image("temp_original.png", x=10, y=pdf.get_y(), w=90)
    pdf.image("temp_overlay.png", x=110, y=pdf.get_y(), w=90)
    pdf.ln(95)  # Move cursor below the images

    # Add captions
    pdf.set_font("Arial", "I", 10)
    pdf.set_text_color(100, 100, 100)  # lighter color for caption

    pdf.set_xy(10, pdf.get_y())
    pdf.cell(90, 10, "Original MRI Image", align="C")

    pdf.set_xy(110, pdf.get_y())  # Same Y as previous caption
    pdf.cell(90, 10, "Segmented Tumor (Overlay)", align="C")

    pdf.ln(15) 

    os.remove("temp_original.png")
    os.remove("temp_overlay.png")

    # AI-Generated Report
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, txt="AI-Generated Analysis", ln=True)
    pdf.set_font("Arial", '', 11)

    cleaned_report = report_text.replace("", "").replace("*", "")

    pdf.multi_cell(0, 7, txt=cleaned_report)

    output_path = "Brain_Tumor_Report.pdf"
    pdf.output(output_path)
    return output_path


# --- Model and LLM ---
@st.cache_resource
def load_model():
    """Load the trained segmentation model from the .pth file."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViT_UNet().to(device)
    model.load_state_dict(torch.load("vit_unet.pth", map_location=device))
    model.eval()
    return model, device


def get_segmentation(image_bytes, model, device):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    input_tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        preds = model(input_tensor)
        preds = torch.nn.functional.interpolate(
            preds, size=(224, 224), mode='bilinear', align_corners=False
        )
        pred_mask_tensor = (preds > 0.5).float()
    mask_np = pred_mask_tensor.squeeze().cpu().numpy()
    mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8), mode='L')
    return img, mask_pil


def create_overlay(original_pil, mask_pil, color=[255, 0, 0], alpha=0.5):
    original_np = np.array(original_pil.convert('RGB'))
    mask_np = np.array(mask_pil.convert('L'))
    colored_mask = cv2.cvtColor(mask_np, cv2.COLOR_GRAY2BGR)
    colored_mask[mask_np > 0] = color
    overlay_np = cv2.addWeighted(original_np, 1, colored_mask, alpha, 0)
    overlay_pil = Image.fromarray(overlay_np)
    return overlay_pil


# def get_gemini_report(prompt, original_pil, overlay_image):
#     model = genai.GenerativeModel('gemini-1.5-flash-latest')
#     try:
#         response = model.generate_content([prompt, original_pil, overlay_image])
#         return response.text
#     except Exception as e:
#         st.error(f"Error calling the Gemini API: {e}")
#         return "Could not generate a report due to an API error."

def pil_to_base64(pil_image, max_size=(512, 512)):
    pil_image = pil_image.copy()
    pil_image.thumbnail(max_size)
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def get_nvidia_report(prompt, original_pil, overlay_pil):

    invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"

    # Merge both images side-by-side into one single image
    w, h = 512, 256
    combined = Image.new("RGB", (w * 2, h))
    combined.paste(original_pil.resize((w, h)), (0, 0))
    combined.paste(overlay_pil.resize((w, h)), (w, 0))
    combined_b64 = pil_to_base64(combined, max_size=(1024, 512))

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "meta/llama-3.2-90b-vision-instruct",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "The image shows two brain MRI scans side by side: the LEFT half is the original MRI, and the RIGHT half is the tumor segmentation overlay. " + prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{combined_b64}"
                        }
                    }
                ]
            }
        ],
        "max_tokens": 512,
        "temperature": 0.2,
        "top_p": 1.0,
        "stream": False
    }

    response = requests.post(
        invoke_url,
        headers=headers,
        json=payload
    )

    print(response.status_code)
    print(response.text)

    result = response.json()

    if response.status_code != 200 or "choices" not in result:
        return f"API Error {response.status_code}: {result}"

    return result["choices"][0]["message"]["content"]


# --- Email Logic ---
def send_email_with_pdf(recipient, subject, body, pdf_path):
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = recipient
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    # Attach the PDF
    with open(pdf_path, "rb") as f:
        attach = MIMEApplication(f.read(), _subtype="pdf")
    attach.add_header('Content-Disposition', 'attachment', filename=str(pdf_path))
    msg.attach(attach)

    try:
        with st.spinner("Connecting to server and sending email..."):
            server = smtplib.SMTP_SSL('smtp.gmail.com', 465)
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, recipient, msg.as_string())
            server.close()
        st.success(f"Report sent successfully to {recipient}!")
    except Exception as e:
        st.error(f"An error occurred while sending the email: {e}")


# --- Main Application ---
model, device = load_model()

col1, col2 = st.columns([1, 2])

with col1:
    st.header("Patient Information")
    uploaded_file = st.file_uploader("📤 Upload Brain MRI Image", type=["jpg", "jpeg", "png"])
    recipient_email = st.text_input("📧 Enter Your Email")
    recipient_name = st.text_input("👤 Enter Your Name")
    recipient_age = st.number_input("🎂 Enter Your Age", min_value=18, max_value=100, value=18, step=1)
    recipient_gender = st.selectbox("⚧ Select Your Gender", ["Male", "Female", "Other"])

    if st.button("Analyze Image and Send Report"):
        if uploaded_file and recipient_email and recipient_name and recipient_age and recipient_gender:
            with col2:
                with st.spinner("Step 1/3: Segmenting the tumor..."):
                    image_bytes = uploaded_file.getvalue()
                    original_pil, mask_pil = get_segmentation(image_bytes, model, device)
                st.success("Segmentation complete!")

                original_pil_resized = original_pil.resize((224, 224))
                overlay_image = create_overlay(original_pil_resized, mask_pil, color=[0, 255, 0],
                                               alpha=0.6)  # Changed color to green

                st.subheader("Segmentation Result")
                st.image(overlay_image, caption="Segmented Tumor (Overlay)")

                with st.spinner("Step 2/3: Generating AI report with Llama-3.2-90b-vision-instruct..."):
                    prompt = (
                        f"You are a helpful radiological assistant AI. Analyze the provided brain MRI and its green tumor segmentation overlay for patient {recipient_name} (Age: {recipient_age}, Gender: {recipient_gender}). "
                        "\n\n"
                        "Generate a preliminary radiological description. Structure the report with the following clear headings. Do not use markdown (like ** or *):"
                        "\n\n"
                        "1. FINDINGS:\n"
                        "   - Location: Describe the anatomical location.\n"
                        "\n"
                        "2. PROBABLE TUMOR TYPE:\n"
                        "   - Suggest a probable type (e.g., Meningioma, Glioma) based on visual characteristics and briefly explain your reasoning.\n"
                        "\n"
                        "3. RECOMMENDED FOLLOW-UP:\n"
                        "   - Suggest potential next medical tests or steps a doctor might consider (e.g., Biopsy, Advanced MRI sequences).\n"
                        "\n"
                        "4. DISCLAIMER:\n"
                        "   - End with a clear disclaimer that this is an AI-generated analysis and not a substitute for a professional medical diagnosis."
                    )

                    # report_text = get_gemini_report(prompt, original_pil_resized, overlay_image)
                    report_text = get_nvidia_report(prompt, original_pil_resized, overlay_image)

                st.success("AI report generated!")

                st.subheader("Generated AI Report")
                st.markdown(report_text)

                st.info("Generating PDF report...")
                pdf_path = generate_pdf(recipient_name, recipient_age, recipient_gender, report_text,
                                        original_pil_resized, overlay_image)

                send_email_with_pdf(
                    recipient=recipient_email,
                    subject="Your Brain Tumor Analysis Report",
                    body = f"Dear {recipient_name},\n\nGreetings from our team! \n\nPlease find attached your AI-generated brain tumor analysis report based on the MRI image you submitted. Kindly note that this report has been generated by an artificial intelligence system and is intended for preliminary informational purposes only.\n\nWe strongly recommend consulting a qualified medical professional for a comprehensive diagnosis and treatment advice.\n\n📄 The full report is available in the attached PDF.\n Thank you for using our service. We wish you good health and well-being.\n\nBest regards, \n\nThe AI Health Assistant Team",
                    pdf_path=pdf_path
                )
        else:
            st.warning("Please fill in all fields and upload an image.")