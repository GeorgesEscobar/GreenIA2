import streamlit as st
import pandas as pd
import plotly.express as px


st.set_page_config(page_title="🌱 TP 2 – CodeCarbon Dashboard", layout="wide")
st.title("🌱 TP 2 – Environmental Impact of ML Models")

# === Upload final file ===
uploaded_file = st.file_uploader("📂 Upload your final Excel or CSV file", type=["xlsx", "csv"])

if uploaded_file:
    # Load file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file, sep=";", decimal=",")
    else:
        df = pd.read_excel(uploaded_file)

    st.success("✅ File successfully loaded")
    st.dataframe(df.head())

    # Clean column names
    df.columns = [c.strip() for c in df.columns]

    # Convert numeric columns
    numeric_cols = ["Accuracy", "Energy (kWh)", "Emissions (kg CO₂eq)", "Training Time"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute Trade-Off Score
    df["Score"] = df["Accuracy"] / (
        df["Energy (kWh)"] + df["Emissions (kg CO₂eq)"] + df["Training Time"]
    )

    # 📘 Score explanation
    with st.expander("ℹ️ What is the Trade-Off Score?"):
        st.markdown("**Score formula:** `Score = Accuracy / (Energy + Emissions + Training Time)`")
        st.latex(r"Score = \frac{Accuracy}{Energy + Emissions + Training\ Time}")
        st.markdown("""
        This score helps identify models that deliver **high accuracy** while consuming **minimal resources**:
        - 🎯 High score = better performance per unit of cost  
        - ⚡ Includes energy, carbon emissions, and training time  
        - 🧪 Used to compare scenarios and architectures fairly
        """)

    # 🌍 Emissions vs Accuracy (bar chart)
    st.subheader("🌍 Carbon Emissions vs Accuracy by Model")
    fig_emiss_bar = px.bar(df, x="Model", y="Emissions (kg CO₂eq)", color="Scenario",
                           text="Accuracy", barmode="group",
                           title="Carbon Emissions per Model (Accuracy annotated)")
    fig_emiss_bar.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig_emiss_bar.update_layout(xaxis_title="Model", yaxis_title="Emissions (kg CO₂eq)")
    st.plotly_chart(fig_emiss_bar, use_container_width=True)

    # ⚡ Accuracy vs Energy (bar chart)
    st.subheader("⚡ Accuracy vs Energy Consumption")
    fig_energy_bar = px.bar(df, x="Model", y="Accuracy", color="Scenario",
                            text="Energy (kWh)", barmode="group",
                            title="Accuracy per Model (Energy annotated)")
    fig_energy_bar.update_traces(texttemplate='%{text:.4f}', textposition='outside')
    fig_energy_bar.update_layout(xaxis_title="Model", yaxis_title="Accuracy")
    st.plotly_chart(fig_energy_bar, use_container_width=True)

    # ⏱️ Training Time by Scenario
    st.subheader("⏱️ Training Time by Scenario")
    fig_time = px.box(df[df["Scenario"] != "Inference"], x="Scenario", y="Training Time", color="Scenario",
                      title="Training Time per Scenario")
    st.plotly_chart(fig_time, use_container_width=True)

    # 🏆 Final Trade-Off Table
    st.subheader("🏆 Final Trade-Off Table (Score computed)")
    st.dataframe(df[[
        "Model", "Scenario", "Accuracy", "Energy (kWh)",
        "Emissions (kg CO₂eq)", "Training Time", "Score"
    ]].sort_values(by="Score", ascending=False).style.format({
        "Accuracy": "{:.3f}",
        "Energy (kWh)": "{:.5f}",
        "Emissions (kg CO₂eq)": "{:.5f}",
        "Training Time": "{:.2f}",
        "Score": "{:.6f}"
    }))

    # ⚖️ Fine-tuning vs Full Training Comparison
    st.subheader("⚖️ Fine-tuning vs Full Training Comparison")

    comparison = pd.DataFrame([
        {
            "Model": "EfficientNet-B0",
            "Accuracy Gain": df.query("Model == 'efficientnet_b0' and Scenario == 'Full training'")["Accuracy"].values[0] -
                             df.query("Model == 'efficientnet_b0' and Scenario == 'Fine-tuning'")["Accuracy"].values[0],
            "Energy Cost Ratio": df.query("Model == 'efficientnet_b0' and Scenario == 'Full training'")["Energy (kWh)"].values[0] /
                                 df.query("Model == 'efficientnet_b0' and Scenario == 'Fine-tuning'")["Energy (kWh)"].values[0]
        },
        {
            "Model": "ResNet18",
            "Accuracy Gain": df.query("Model == 'resnet18' and Scenario == 'Full training'")["Accuracy"].values[0] -
                             df.query("Model == 'resnet18' and Scenario == 'Fine-tuning'")["Accuracy"].values[0],
            "Energy Cost Ratio": df.query("Model == 'resnet18' and Scenario == 'Full training'")["Energy (kWh)"].values[0] /
                                 df.query("Model == 'resnet18' and Scenario == 'Fine-tuning'")["Energy (kWh)"].values[0]
        }
    ])

    st.dataframe(comparison.style.format({
        "Accuracy Gain": "{:.2%}",
        "Energy Cost Ratio": "{:.2f}×"
    }))

    # 🧠 Most Efficient Models
    st.subheader("🧠 Most Efficient Models (Highest Score)")
    top_models = df[df["Scenario"] == "Fine-tuning"].sort_values(by="Score", ascending=False).head(3)
    st.dataframe(top_models[[
        "Model", "Accuracy", "Energy (kWh)", "Emissions (kg CO₂eq)", "Training Time", "Score"
    ]].style.format({
        "Accuracy": "{:.2%}",
        "Energy (kWh)": "{:.5f}",
        "Emissions (kg CO₂eq)": "{:.5f}",
        "Training Time": "{:.1f}",
        "Score": "{:.6f}"
    }))

else:
    st.info("👆 Upload your final dataset to begin analysis.")