import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Water Quality Analysis App",
    page_icon="💧",
    layout="wide"
)

# Title
st.title("💧 Aplikasi Analisis Kualitas Air Sungai")
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Pilih Halaman:", ["Upload Data", "EDA & Visualisasi", "Machine Learning Model", "Prediksi Manual"])

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'le' not in st.session_state:
    st.session_state.le = None
if 'feature_columns' not in st.session_state:
    st.session_state.feature_columns = None

# Page 1: Upload Data
if page == "Upload Data":
    st.header("📁 Upload Dataset Kualitas Air")
    
    uploaded_file = st.file_uploader("Pilih file CSV", type="csv")
    
    if uploaded_file is not None:
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252', 'windows-1252']
            df = None
            
            for encoding in encodings:
                try:
                    uploaded_file.seek(0)  # Reset pointer to the beginning
                    df = pd.read_csv(uploaded_file, encoding=encoding, on_bad_lines='skip')
                    # Check if the dataframe is empty
                    if not df.empty and df.shape[1] > 0:
                        st.info(f"File berhasil dibaca dengan encoding: {encoding}")
                        break
                    else:
                        df = None # Reset df if it's empty
                except (UnicodeDecodeError, pd.errors.EmptyDataError):
                    continue
            
            if df is None:
                st.error("Gagal membaca file atau file kosong. Pastikan file CSV tidak kosong.")
                st.stop()
                
            st.session_state.data = df
            
            st.success(f"Dataset berhasil dimuat! Shape: {df.shape}")
            
            # Display basic info
            st.subheader("Preview Data")
            st.dataframe(df.head(10))
            
            # Basic statistics
            st.subheader("Informasi Dataset")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Jumlah Baris", df.shape[0])
            with col2:
                st.metric("Jumlah Kolom", df.shape[1])
            with col3:
                if 'Status_MutuAir' in df.columns:
                    st.metric("Kelas Target", df['Status_MutuAir'].nunique())
            
            # Show column types
            st.subheader("Tipe Data Kolom")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes,
                'Non-Null Count': df.count(),
                'Missing Values': df.isnull().sum()
            })
            st.dataframe(col_info)
            
        except Exception as e:
            st.error(f"Error membaca file: {str(e)}")
    else:
        st.info("Silakan upload file CSV untuk memulai analisis.")

# Page 2: EDA & Visualization
elif page == "EDA & Visualisasi":
    st.header("📊 Exploratory Data Analysis")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        # Basic statistics
        st.subheader("Statistik Deskriptif")
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_columns) > 0:
            st.dataframe(df[numeric_columns].describe())
        
        # Target distribution
        if 'Status_MutuAir' in df.columns:
            st.subheader("Distribusi Status Mutu Air")
            fig, ax = plt.subplots(figsize=(10, 6))
            df['Status_MutuAir'].value_counts().plot(kind='bar', ax=ax)
            plt.title('Distribusi Status Mutu Air')
            plt.xlabel('Status Mutu Air')
            plt.ylabel('Frekuensi')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
        
        # Select columns for visualization
        if len(numeric_columns) > 0:
            st.subheader("Visualisasi Parameter")
            
            # Histogram
            selected_column = st.selectbox("Pilih kolom untuk histogram:", numeric_columns)
            if selected_column:
                fig, ax = plt.subplots(figsize=(10, 6))
                df[selected_column].hist(bins=30, ax=ax)
                plt.title(f'Histogram {selected_column}')
                plt.xlabel(selected_column)
                plt.ylabel('Frekuensi')
                st.pyplot(fig)
                plt.close()
            
            # Scatter plot
            if len(numeric_columns) >= 2:
                st.subheader("Scatter Plot")
                col1, col2 = st.columns(2)
                with col1:
                    x_axis = st.selectbox("Pilih sumbu X:", numeric_columns, key="x_axis")
                with col2:
                    y_axis = st.selectbox("Pilih sumbu Y:", numeric_columns, key="y_axis")
                
                if x_axis and y_axis and x_axis != y_axis:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    if 'Status_MutuAir' in df.columns:
                        for status in df['Status_MutuAir'].unique():
                            mask = df['Status_MutuAir'] == status
                            ax.scatter(df.loc[mask, x_axis], df.loc[mask, y_axis], label=status, alpha=0.6)
                        plt.legend()
                    else:
                        ax.scatter(df[x_axis], df[y_axis], alpha=0.6)
                    
                    plt.xlabel(x_axis)
                    plt.ylabel(y_axis)
                    plt.title(f'{x_axis} vs {y_axis}')
                    st.pyplot(fig)
                    plt.close()
            
            # Correlation heatmap
            st.subheader("Matriks Korelasi")
            if len(numeric_columns) > 1:
                fig, ax = plt.subplots(figsize=(12, 8))
                correlation_matrix = df[numeric_columns].corr()
                sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
                plt.title('Matriks Korelasi Parameter')
                st.pyplot(fig)
                plt.close()
    
    else:
        st.warning("Silakan upload dataset terlebih dahulu di halaman 'Upload Data'.")

# Page 3: Machine Learning Model
elif page == "Machine Learning Model":
    st.header("🤖 Machine Learning Model")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        if 'Status_MutuAir' in df.columns:
            st.subheader("Persiapan Data")
            
            # Select features
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Remove target column if it's in numeric columns
            if 'Status_MutuAir' in numeric_columns:
                numeric_columns.remove('Status_MutuAir')
            
            # Feature selection
            selected_features = st.multiselect(
                "Pilih fitur untuk model:",
                numeric_columns,
                default=numeric_columns[:10] if len(numeric_columns) >= 10 else numeric_columns
            )
            
            if len(selected_features) > 0:
                # Prepare data
                X = df[selected_features].copy()
                y = df['Status_MutuAir'].copy()
                
                # --- SOLUSI UNTUK ERROR STRATIFY ---
                # Hitung jumlah sampel per kelas
                class_counts = y.value_counts()
                # Dapatkan kelas dengan jumlah sampel kurang dari 2
                classes_to_drop = class_counts[class_counts < 2].index
                # Filter data untuk menghapus baris dari kelas-kelas tersebut
                if not classes_to_drop.empty:
                    X = X[~y.isin(classes_to_drop)]
                    y = y[~y.isin(classes_to_drop)]
                    st.warning(f"Menghapus kelas dengan satu anggota: {classes_to_drop.tolist()}")
                    
                if y.empty:
                    st.error("Dataset tidak memiliki kelas dengan minimal 2 anggota setelah pembersihan. Tidak bisa melanjutkan.")
                    st.stop()
                # --- AKHIR SOLUSI ---

                # Handle missing values
                X = X.fillna(X.mean())
                
                # Encode target variable
                le = LabelEncoder()
                y_encoded = le.fit_transform(y)
                
                # Split data
                test_size = st.slider("Ukuran data test (%):", 10, 50, 20) / 100
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
                )
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                # Train model
                if st.button("Latih Model"):
                    with st.spinner("Melatih model..."):
                        model = RandomForestClassifier(n_estimators=100, random_state=42)
                        model.fit(X_train_scaled, y_train)
                        
                        # Predictions
                        y_pred = model.predict(X_test_scaled)
                        
                        # Store in session state
                        st.session_state.model = model
                        st.session_state.scaler = scaler
                        st.session_state.le = le
                        st.session_state.feature_columns = selected_features
                        
                        # Display results
                        st.success("Model berhasil dilatih!")
                        
                        # Accuracy
                        accuracy = accuracy_score(y_test, y_pred)
                        st.metric("Akurasi Model", f"{accuracy:.3f}")
                        
                        # Classification report
                        st.subheader("Classification Report")
                        report = classification_report(
                            y_test, y_pred, 
                            target_names=le.classes_,
                            output_dict=True
                        )
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df)
                        
                        # Confusion Matrix
                        st.subheader("Confusion Matrix")
                        cm = confusion_matrix(y_test, y_pred)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                                 xticklabels=le.classes_, yticklabels=le.classes_, ax=ax)
                        plt.title('Confusion Matrix')
                        plt.xlabel('Predicted')
                        plt.ylabel('Actual')
                        st.pyplot(fig)
                        plt.close()
                        
                        # Feature importance
                        st.subheader("Feature Importance")
                        feature_importance = pd.DataFrame({
                            'feature': selected_features,
                            'importance': model.feature_importances_
                        }).sort_values('importance', ascending=False)
                        
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.barplot(data=feature_importance, x='importance', y='feature', ax=ax)
                        plt.title('Feature Importance')
                        st.pyplot(fig)
                        plt.close()
            else:
                st.warning("Pilih minimal satu fitur untuk melatih model.")
        else:
            st.error("Kolom 'Status_MutuAir' tidak ditemukan dalam dataset.")
    else:
        st.warning("Silakan upload dataset terlebih dahulu di halaman 'Upload Data'.")

# Page 4: Manual Prediction
elif page == "Prediksi Manual":
    st.header("🎯 Prediksi Manual Status Mutu Air")
    
    if st.session_state.model is not None and st.session_state.feature_columns is not None:
        st.subheader("Input Parameter Kualitas Air")
        
        # Create input form
        input_data = {}
        
        # Create columns for better layout
        cols = st.columns(3)
        
        for i, feature in enumerate(st.session_state.feature_columns):
            col_idx = i % 3
            with cols[col_idx]:
                # Set default values and ranges based on common water quality parameters
                if 'pH' in feature.lower():
                    input_data[feature] = st.number_input(f"{feature}:", value=7.0, min_value=0.0, max_value=14.0, step=0.1)
                elif 'suhu' in feature.lower() or 'temp' in feature.lower():
                    input_data[feature] = st.number_input(f"{feature}:", value=25.0, min_value=0.0, max_value=50.0, step=0.1)
                elif 'do' in feature.lower():
                    input_data[feature] = st.number_input(f"{feature}:", value=5.0, min_value=0.0, max_value=20.0, step=0.1)
                elif 'bod' in feature.lower():
                    input_data[feature] = st.number_input(f"{feature}:", value=2.0, min_value=0.0, max_value=100.0, step=0.1)
                elif 'cod' in feature.lower():
                    input_data[feature] = st.number_input(f"{feature}:", value=20.0, min_value=0.0, max_value=500.0, step=0.1)
                else:
                    input_data[feature] = st.number_input(f"{feature}:", value=0.0, step=0.01, format="%.3f")
        
        if st.button("Prediksi Status Mutu Air", type="primary"):
            try:
                # Prepare input data
                input_df = pd.DataFrame([input_data])
                
                # Scale the input
                input_scaled = st.session_state.scaler.transform(input_df)
                
                # Make prediction
                prediction = st.session_state.model.predict(input_scaled)
                prediction_proba = st.session_state.model.predict_proba(input_scaled)
                
                # Decode prediction
                predicted_status = st.session_state.le.inverse_transform(prediction)[0]
                
                # Display results
                st.success("Prediksi berhasil!")
                
                # Show prediction with colored box
                if "Cemar Sedang" in predicted_status:
                    st.error(f"🚨 Prediksi Status: **{predicted_status}**")
                elif "Cemar Ringan" in predicted_status:
                    st.warning(f"⚠️ Prediksi Status: **{predicted_status}**")
                else:
                    st.success(f"✅ Prediksi Status: **{predicted_status}**")
                
                # Show probability
                st.subheader("Probabilitas Prediksi")
                prob_df = pd.DataFrame({
                    'Status': st.session_state.le.classes_,
                    'Probabilitas': prediction_proba[0]
                }).sort_values('Probabilitas', ascending=False)
                
                st.dataframe(prob_df)
                
                # Visualization of probabilities
                fig, ax = plt.subplots(figsize=(10, 6))
                bars = ax.bar(prob_df['Status'], prob_df['Probabilitas'])
                plt.title('Probabilitas Prediksi untuk Setiap Kelas')
                plt.xlabel('Status Mutu Air')
                plt.ylabel('Probabilitas')
                plt.xticks(rotation=45)
                
                # Color the highest probability bar
                max_prob_idx = prob_df['Probabilitas'].idxmax()
                bars[max_prob_idx].set_color('red')
                
                st.pyplot(fig)
                plt.close()
                
            except Exception as e:
                st.error(f"Error dalam prediksi: {str(e)}")
    
    elif st.session_state.data is not None:
        st.warning("Model belum dilatih. Silakan latih model terlebih dahulu di halaman 'Machine Learning Model'.")
    else:
        st.warning("Silakan upload dataset dan latih model terlebih dahulu.")

# Footer
st.markdown("---")
st.markdown("**Water Quality Analysis App** - Dibuat untuk analisis kualitas air sungai menggunakan Machine Learning")
