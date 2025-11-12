import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import warnings
import sys
import os
import time  
from datetime import datetime, timedelta
import io

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

from preprocessing import DataPreprocessor 
from visualization import VisualizationUtils

warnings.filterwarnings('ignore')

def download_dataset():
    """Download dataset if not exists"""
    data_path = 'data/creditcard.csv'
    
    if not os.path.exists(data_path):
        st.warning("Dataset không tồn tại. Đang download...")
        
        try:
            # Tạo thư mục data
            os.makedirs('data', exist_ok=True)
            
            # URL dataset (mirror)
            url = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
            
            # Download
            df = pd.read_csv(url)
            df.to_csv(data_path, index=False)
            
            st.success(f"Download thành công! {len(df):,} giao dịch")
            return df
            
        except Exception as e:
            st.error(f"Lỗi download: {e}")
            return None
    else:
        return pd.read_csv(data_path)

# Page config
st.set_page_config(
    page_title="Fraud Detection System - Nhóm 07",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
def load_css():
    css_path = 'static/style.css'
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

class FraudDetectionApp:
    def __init__(self):
        self.models = {}
        self.data = None
        self.preprocessor = DataPreprocessor()
        self.visualizer = VisualizationUtils()
        self.feature_names = []  # Lưu feature names từ training
        self.scaler = None  # Thêm scaler
        self.prediction_history = []  # Lịch sử dự đoán cho monitoring
        load_css()
    
    def load_models(self):
        """Load trained models với feature names"""
        try:
            model_path = 'models/model.pkl'
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                self.models = model_data.get('models', {})
                self.feature_names = model_data.get('feature_names', [])  # Load feature names
                self.scaler = model_data.get('scaler', None)  # Load scaler
                
                # Hiển thị thông tin training
                training_times = model_data.get('training_times', {})
                n_features = model_data.get('n_features', 0)
                
                if training_times:
                    times_info = " | ".join([f"{k}: {v:.1f}s" for k, v in training_times.items()])
                    st.sidebar.success(f"Models đang tải ({times_info})")
                    st.sidebar.info(f"Features: {n_features}")
                else:
                    st.sidebar.success("Models đã tải thành công!")
                return True
            else:
                st.sidebar.warning("Không tìm thấy Models. Vui lòng huấn luyện models trước tiên!")
                return False
        except Exception as e:
            st.sidebar.error(f"Lỗi tải models: {e}")
            return False
    
    def load_data(self):
        """Load and preprocess data"""
        try:
            self.data = download_dataset()
            if self.data is not None:
                st.sidebar.success(f"Tải dữ liệu: {len(self.data):,} transactions")
                return True
            else:
                # Create sample data if download fails
                self.data = self.preprocessor.create_sample_data()
                st.warning("Sử dụng dữ liệu đơn giản. Tải bộ dữ liệu thực thất bại.")
                return True
        except Exception as e:
            st.error(f"Lỗi tải dữ liệu: {e}")
            return False

    def prepare_features_for_prediction(self, input_data):
        """
        Chuẩn bị features cho prediction, đảm bảo khớp với training features
        """
        try:
            # Nếu input_data là dict (single prediction)
            if isinstance(input_data, dict):
                features_df = pd.DataFrame([input_data])
            else:
                features_df = input_data.copy()
            
            # Đảm bảo có đủ features và đúng thứ tự
            if self.feature_names:
                # Thêm các features missing với giá trị mặc định
                for feature in self.feature_names:
                    if feature not in features_df.columns:
                        features_df[feature] = 0.0  # Giá trị mặc định
                
                # Chỉ giữ lại các features cần thiết và đúng thứ tự
                features_df = features_df[self.feature_names]
            
            # Chuẩn hóa features nếu có scaler
            if self.scaler is not None:
                features_scaled = self.scaler.transform(features_df)
                features_df = pd.DataFrame(features_scaled, columns=self.feature_names)
            
            return features_df
            
        except Exception as e:
            st.error(f"Lỗi chuẩn bị features: {e}")
            return None

    def add_to_prediction_history(self, transaction_data, prediction_result):
        """Thêm kết quả dự đoán vào lịch sử"""
        try:
            history_entry = {
                'timestamp': datetime.now(),
                'transaction_id': transaction_data.get('transaction_id', 'Unknown'),
                'amount': transaction_data.get('Amount', 0),
                'prediction': 'Fraud' if prediction_result['predictions'][0] == -1 else 'Normal',
                'confidence': prediction_result['confidence_scores'][0],
                'fraud_votes': prediction_result['model_votes']['fraud_votes'][0],
                'normal_votes': prediction_result['model_votes']['normal_votes'][0]
            }
            self.prediction_history.append(history_entry)
            
            # Giới hạn lịch sử để tránh quá lớn
            if len(self.prediction_history) > 1000:
                self.prediction_history = self.prediction_history[-500:]
        except Exception as e:
            print(f"Lỗi khi thêm vào lịch sử: {e}")

def main():
    app = FraudDetectionApp()
    
    # Header
    st.markdown('<h1 class="main-header">Hệ Thống Phát Hiện Gian Lận Giao Dịch</h1>', 
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Nhóm 07 - Ứng dụng Học Máy trong Phát hiện Bất thường</p>', 
                unsafe_allow_html=True)
    
    # Initialize data and models
    app.load_data()
    app.load_models()
    
    # Sidebar
    st.sidebar.title("Điều Hướng")
    app_mode = st.sidebar.selectbox(
        "Chọn Chức Năng",
        ["Tổng Quan", "Phân Tích Dữ Liệu", "Huấn Luyện Mô Hình", "Phát Hiện Gian Lận", 
         "Batch Prediction", "Đánh Giá Hiệu Suất", "Real-time Monitoring"]
    )
    
    if app_mode == "Tổng Quan":
        show_dashboard(app)
    elif app_mode == "Phân Tích Dữ Liệu":
        show_data_analysis(app)
    elif app_mode == "Huấn Luyện Mô Hình":
        show_model_training(app)
    elif app_mode == "Phát Hiện Gian Lận":
        show_fraud_detection(app)
    elif app_mode == "Batch Prediction":
        show_batch_prediction(app)
    elif app_mode == "Đánh Giá Hiệu Suất":
        show_performance(app)
    elif app_mode == "Real-time Monitoring":
        show_real_time_monitoring(app)

def show_dashboard(app):
    """Main dashboard"""
    st.header("Tổng Quan Hệ Thống")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_tx = len(app.data) if app.data is not None else 0
        st.metric("Tổng Giao Dịch", f"{total_tx:,}")
    
    with col2:
        fraud_count = app.data['Class'].sum() if app.data is not None else 0
        st.metric("Giao Dịch Gian Lận", f"{fraud_count:,}")
    
    with col3:
        fraud_rate = (fraud_count / total_tx * 100) if total_tx > 0 else 0
        st.metric("Tỷ Lệ Gian Lận", f"{fraud_rate:.2f}%")
    
    with col4:
        model_count = len(app.models)
        status_color = "normal" if model_count > 0 else "off"
        st.metric("Mô Hình Đã Huấn Luyện", f"{model_count}", help="Số lượng mô hình sẵn sàng")
    
    # Quick stats
    st.subheader("Thống Kê Nhanh")
    
    if app.data is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            # Fraud distribution
            fig = app.visualizer.plot_fraud_distribution(app.data)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Amount distribution
            fig = app.visualizer.plot_amount_distribution(app.data)
            st.plotly_chart(fig, use_container_width=True)
    
    # System status
    st.subheader("Trạng Thái Hệ Thống")
    
    status_col1, status_col2, status_col3 = st.columns(3)
    
    with status_col1:
        st.info("**Dữ Liệu:** Đã Tải")
    
    with status_col2:
        if app.models:
            models_list = ", ".join(app.models.keys())
            st.success(f"**Mô Hình:**  {models_list}")
        else:
            st.warning("**Mô Hình:**  Cần Huấn Luyện")
    
    with status_col3:
        st.info("**Hệ Thống:** Đang Hoạt Động")

def show_data_analysis(app):
    """Data analysis section"""
    st.header("Phân Tích Dữ Liệu")
    
    if app.data is None:
        st.error("Không thể tải dữ liệu. Vui lòng kiểm tra file data/creditcard.csv")
        return
    
    # Data overview
    st.subheader("Tổng Quan Dữ Liệu")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.dataframe(app.data.head(10), use_container_width=True)
    
    with col2:
        st.write("**Thông Tin Dataset:**")
        st.write(f"- Số lượng giao dịch: {len(app.data):,}")
        st.write(f"- Số lượng features: {len(app.data.columns) - 1}")
        st.write(f"- Giao dịch gian lận: {app.data['Class'].sum():,}")
        st.write(f"- Tỷ lệ gian lận: {app.data['Class'].mean()*100:.2f}%")
    
    # Data visualizations
    st.subheader("Trực Quan Hóa Dữ Liệu")
    
    # Feature distributions
    tab1, tab2, tab3 = st.tabs(["Phân Phối Gian Lận", "Phân Phối Số Tiền", "Ma Trận Tương Quan"])
    
    with tab1:
        fig = app.visualizer.plot_fraud_distribution(app.data)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = app.visualizer.plot_amount_distribution(app.data)
        st.plotly_chart(fig, use_container_width=True)
        
        # Amount statistics by class
        col1, col2 = st.columns(2)
        with col1:
            normal_stats = app.data[app.data['Class'] == 0]['Amount'].describe()
            st.write("**Thống kê số tiền (Giao dịch bình thường):**")
            st.dataframe(normal_stats)
        
        with col2:
            fraud_stats = app.data[app.data['Class'] == 1]['Amount'].describe()
            st.write("**Thống kê số tiền (Giao dịch gian lận):**")
            st.dataframe(fraud_stats)
    
    with tab3:
        fig = app.visualizer.plot_correlation_matrix(app.data)
        st.plotly_chart(fig, use_container_width=True)
    
    # Feature analysis
    st.subheader("Phân Tích Đặc Trưng")
    
    if st.checkbox("Hiển thị phân tích chi tiết các features"):
        # Select feature to analyze
        feature_cols = [col for col in app.data.columns if col not in ['Time', 'Class']]
        selected_feature = st.selectbox("Chọn feature để phân tích:", feature_cols)
        
        if selected_feature:
            fig = app.visualizer.plot_feature_distribution(app.data, selected_feature)
            st.plotly_chart(fig, use_container_width=True)

def show_model_training(app):
    """Model training section với cải tiến tốc độ"""
    st.header("Huấn Luyện Mô Hình")
    
    # Hiển thị cảnh báo về tốc độ training
    st.warning("""
    **CẢNH BÁO VỀ TỐC ĐỘ TRAINING:**
    
    - **Isolation Forest**: Rất nhanh (2-10s)
    - **Local Outlier Factor**: Nhanh (5-20s) - *Đã được tối ưu*
    - **One-Class SVM**: Chậm (30-60s) - *Sử dụng dataset thu nhỏ*
    
    **Mẹo tăng tốc:**
    - Sử dụng chế độ **Nhanh (Demo)** 
    - Giảm kích thước dataset
    - Bỏ qua SVM nếu không cần thiết
    """)
    
    if app.data is None:
        st.error("Vui lòng tải dữ liệu trước khi huấn luyện mô hình.")
        return
    
    # Training mode selection
    st.subheader("Chế Độ Huấn Luyện")
    
    training_mode = st.radio(
        "Chọn chế độ:",
        ["Nhanh (Demo)", "Đầy đủ (Production)", "Tùy chỉnh"],
        help="Chế độ nhanh sử dụng dataset nhỏ và tối ưu cho demo"
    )
    
    if training_mode == "Nhanh (Demo)":
        sample_size = st.slider("Kích thước dataset demo", 1000, 5000, 2000)
        st.success(f"Sử dụng {sample_size:,} mẫu - Training nhanh (2-20s)")
        use_svm = False
    elif training_mode == "Đầy đủ (Production)":
        sample_size = None
        use_svm = True
        st.info("Sử dụng toàn bộ dataset (tự động tối ưu kích thước)")
    else:  # Tùy chỉnh
        sample_size = st.slider("Kích thước dataset", 1000, min(10000, len(app.data)), 3000)
        use_svm = st.checkbox("Bao gồm One-Class SVM", value=False)
        if use_svm:
            st.warning("One-Class SVM có thể mất 30-60s")
    
    # Algorithm selection với thông tin tốc độ chi tiết
    st.subheader("Lựa Chọn Thuật Toán")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        use_isoforest = st.checkbox("Isolation Forest", value=True)
        st.metric("Tốc độ", "2-10s")
        if use_isoforest:
            iso_estimators = st.slider("Số cây", 50, 200, 100, key="iso_est")
    
    with col2:
        use_lof = st.checkbox("Local Outlier Factor", value=True)
        st.metric("Tốc độ", "5-20s")
        if use_lof:
            lof_neighbors = st.slider("Số láng giềng", 5, 20, 10, key="lof_n")
            st.caption("Số nhỏ = nhanh hơn")
    
    with col3:
        use_ocsvm = st.checkbox("One-Class SVM", value=use_svm, disabled=(training_mode == "🚀 Nhanh (Demo)"))
        st.metric("Tốc độ", "30-60s")
        if use_ocsvm:
            ocsvm_nu = st.slider("Nu parameter", 0.01, 0.5, 0.05, key="ocsvm_nu")
            st.info("Tự động dùng 5000 samples để tăng tốc")
    
    # Training parameters
    st.subheader("Tham Số Huấn Luyện")
    
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Tỷ lệ test", 0.1, 0.4, 0.2, 0.05)
        contamination = st.slider("Tỷ lệ gian lận ước tính", 0.001, 0.1, 0.01, 0.001)
    
    with col2:
        random_state = st.number_input("Random State", 0, 100, 42)
    
    # Training button với progress
    if st.button("Bắt Đầu Huấn Luyện", type="primary", use_container_width=True):
        # Hiển thị ước lượng thời gian
        estimated_time = 0
        if use_isoforest:
            estimated_time += 10
        if use_lof:
            estimated_time += 20
        if use_ocsvm:
            estimated_time += 60
        
        st.info(f"Ước lượng thời gian: {estimated_time}s")
        
        with st.spinner("Đang huấn luyện mô hình..."):
            try:
                from models.train_models import FraudDetectionTrainer
                
                trainer = FraudDetectionTrainer()
                models_config = {}
                
                if use_isoforest:
                    models_config['IsolationForest'] = {
                        'n_estimators': iso_estimators, # type: ignore
                        'contamination': contamination
                    }
                
                if use_lof:
                    models_config['LocalOutlierFactor'] = {
                        'n_neighbors': lof_neighbors, # type: ignore # type: ignore
                        'contamination': contamination
                    }
                
                if use_ocsvm:
                    models_config['OneClassSVM'] = {'nu': ocsvm_nu} # type: ignore
                
                # Chọn phương thức training
                if training_mode == "Nhanh (Demo)":
                    trained_models = trainer.train_fast_version(app.data, sample_size) # type: ignore
                else:
                    trained_models = trainer.train_models(app.data, models_config, sample_size=sample_size)
                
                if trained_models:
                    app.models = trained_models
                    app.feature_names = trainer.feature_names
                    app.scaler = trainer.scaler
                    st.success("Huấn luyện thành công!")
                    
                    # Hiển thị thời gian training chi tiết
                    st.subheader("Thời Gian Training Thực Tế")
                    times_data = []
                    for name, training_time in trainer.training_times.items():
                        times_data.append({
                            'Model': name,
                            'Time (s)': training_time,
                            'Status': 'Fast' if training_time < 30 else 'Slow'
                        })
                    
                    if times_data:
                        times_df = pd.DataFrame(times_data)
                        st.dataframe(times_df, use_container_width=True)
                    
                    # Hiển thị model info
                    st.subheader("Mô Hình Đã Huấn Luyện")
                    for model_name in trained_models.keys():
                        st.write(f"**{model_name}** - Sẵn sàng sử dụng")
                    
                    st.info(f"Số lượng features: {len(trainer.feature_names)}") # type: ignore
                
            except Exception as e:
                st.error(f"Lỗi trong quá trình huấn luyện: {e}")

def show_fraud_detection(app):
    """Real-time fraud detection với ensemble voting và XAI"""
    st.header("Phát Hiện Gian Lận Thời Gian Thực")
    
    if not app.models:
        st.warning("Vui lòng huấn luyện mô hình trước khi sử dụng chức năng phát hiện gian lận.")
        return
    
    st.info("Sử dụng Ensemble Voting từ tất cả models để tăng độ chính xác")
    
    # Transaction input form
    st.subheader("Nhập Thông Tin Giao Dịch")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Thông tin cơ bản:**")
        transaction_id = st.text_input("Mã giao dịch", value="TXN_001")
        amount = st.number_input("Số tiền ($)", min_value=0.0, max_value=10000.0, value=250.0, step=10.0)
        
        # Time feature
        time_val = st.number_input("Thời gian (giây)", min_value=0, max_value=200000, value=50000)
    
    with col2:
        st.write("**Đặc trưng giao dịch (PCA Components):**")
        # Sample features - chỉ sử dụng các features thực sự tồn tại
        v1 = st.number_input("V1", value=-1.359807, step=0.1, format="%.6f")
        v2 = st.number_input("V2", value=-0.072781, step=0.1, format="%.6f")
        v3 = st.number_input("V3", value=2.536347, step=0.1, format="%.6f")
        v4 = st.number_input("V4", value=1.378155, step=0.1, format="%.6f")
        v5 = st.number_input("V5", value=-0.338321, step=0.1, format="%.6f")
    
    # Additional features
    with st.expander("Đặc trưng bổ sung"):
        col1, col2 = st.columns(2)
        with col1:
            v6 = st.number_input("V6", value=0.462388, step=0.1, format="%.6f")
            v7 = st.number_input("V7", value=0.239599, step=0.1, format="%.6f")
            v8 = st.number_input("V8", value=0.098698, step=0.1, format="%.6f")
            v9 = st.number_input("V9", value=0.363787, step=0.1, format="%.6f")
            v10 = st.number_input("V10", value=0.090794, step=0.1, format="%.6f")
        with col2:
            v11 = st.number_input("V11", value=-0.551600, step=0.1, format="%.6f")
            v12 = st.number_input("V12", value=-0.617801, step=0.1, format="%.6f")
            v13 = st.number_input("V13", value=-0.991390, step=0.1, format="%.6f")
            v14 = st.number_input("V14", value=-0.311169, step=0.1, format="%.6f")
            v15 = st.number_input("V15", value=1.468177, step=0.1, format="%.6f")
    
    # Detection button với performance tracking
    if st.button("Phân Tích Giao Dịch", type="primary", use_container_width=True):
        start_time = time.time()
        
        try:
            # Tạo feature vector với tất cả features cần thiết
            transaction_data = {
                'transaction_id': transaction_id,
                'Time': time_val,
                'Amount': amount,
                'V1': v1, 'V2': v2, 'V3': v3, 'V4': v4, 'V5': v5,
                'V6': v6, 'V7': v7, 'V8': v8, 'V9': v9, 'V10': v10,
                'V11': v11, 'V12': v12, 'V13': v13, 'V14': v14, 'V15': v15,
                'V16': 0.0, 'V17': 0.0, 'V18': 0.0, 'V19': 0.0, 'V20': 0.0,
                'V21': 0.0, 'V22': 0.0, 'V23': 0.0, 'V24': 0.0, 'V25': 0.0,
                'V26': 0.0, 'V27': 0.0, 'V28': 0.0
            }
            
            # Chuẩn bị features cho prediction
            features_df = app.prepare_features_for_prediction(transaction_data)
            
            if features_df is not None:
                # Sử dụng ensemble prediction
                from models.train_models import FraudDetectionTrainer
                trainer = FraudDetectionTrainer()
                trainer.models = app.models
                trainer.feature_names = app.feature_names
                trainer.scaler = app.scaler
                
                ensemble_result = trainer.predict_ensemble(features_df)
                inference_time = time.time() - start_time
                
                # Thêm vào lịch sử
                app.add_to_prediction_history(transaction_data, ensemble_result)
                
                # Hiển thị kết quả
                display_prediction_results(app, ensemble_result, transaction_data, inference_time)
                
            else:
                st.error("Không thể chuẩn bị features cho prediction")
            
        except Exception as e:
            st.error(f"Lỗi trong quá trình dự đoán: {e}")

def display_prediction_results(app, ensemble_result, transaction_data, inference_time):
    """Hiển thị kết quả dự đoán với XAI và visualization"""
    
    prediction = ensemble_result['predictions'][0]
    confidence = ensemble_result['confidence_scores'][0]
    fraud_votes = ensemble_result['model_votes']['fraud_votes'][0]
    normal_votes = ensemble_result['model_votes']['normal_votes'][0]
    total_models = ensemble_result['model_votes']['total_models']
    
    st.subheader("Kết Quả Phân Tích")
    
    # Hiển thị kết quả tổng quan
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if prediction == -1:
            st.error(f"**GIAO DỊCH GIAN LẬN**")
        else:
            st.success(f"**GIAO DỊCH AN TOÀN**")
    
    with col2:
        st.metric("Độ tin cậy", f"{confidence:.1%}")
    
    with col3:
        st.metric("Thời gian xử lý", f"{inference_time:.3f}s")
    
    # Hiển thị voting results
    st.write("Biểu Quyết Từ Các Mô Hình")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Voting chart
        votes_data = {
            'Loại': ['Bình thường', 'Gian lận'],
            'Số phiếu': [normal_votes, fraud_votes]
        }
        votes_df = pd.DataFrame(votes_data)
        
        fig = px.bar(votes_df, x='Loại', y='Số phiếu', 
                    title=f'Kết Quả Biểu Quyết ({total_models} mô hình)',
                    color='Loại',
                    color_discrete_map={'Bình thường': 'green', 'Gian lận': 'red'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Confidence gauge
        fig = app.visualizer.create_risk_gauge(confidence if prediction == -1 else 1-confidence)
        st.plotly_chart(fig, use_container_width=True)
    
    # Hiển thị kết quả từng model
    st.write("Chi Tiết Từng Mô Hình")
    
    individual_results = []
    for model_name, predictions in ensemble_result['individual_predictions'].items():
        individual_results.append({
            'Mô hình': model_name,
            'Kết quả': 'Gian lận' if predictions[0] == -1 else 'Bình thường',
            'Quyết định': '❌' if predictions[0] == -1 else '✅'
        })
    
    individual_df = pd.DataFrame(individual_results)
    st.dataframe(individual_df, use_container_width=True)
    
    # Feature Importance (XAI)
    if ensemble_result.get('feature_importance'):
        st.write("Giải Thích Dự Đoán (XAI)")
        
        # Lấy top 10 features quan trọng nhất
        feature_importance = ensemble_result['feature_importance']
        top_features = dict(sorted(feature_importance.items(), 
                                 key=lambda x: x[1], reverse=True)[:10])
        
        # Hiển thị feature importance
        fig = px.bar(x=list(top_features.values()), y=list(top_features.keys()),
                    orientation='h',
                    title='Top 10 Features Ảnh Hưởng Đến Quyết Định',
                    labels={'x': 'Mức độ quan trọng', 'y': 'Features'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Giải thích bằng text
        st.write("**Giải thích:**")
        most_important_feature = list(top_features.keys())[0]
        st.write(f"- Feature quan trọng nhất: **{most_important_feature}**")
        st.write(f"- Giá trị của feature này: **{transaction_data.get(most_important_feature, 'N/A')}**")
        if prediction == -1:
            st.write("- Các giá trị bất thường trong features trên góp phần vào quyết định 'Gian lận'")

def show_batch_prediction(app):
    """Batch prediction với upload file CSV"""
    st.header("Batch Prediction - Dự Đoán Hàng Loạt")
    
    if not app.models:
        st.warning("Vui lòng huấn luyện mô hình trước khi sử dụng batch prediction.")
        return
    
    st.info("""
    **Hướng dẫn sử dụng Batch Prediction:**
    - Upload file CSV chứa dữ liệu giao dịch cần kiểm tra
    - File cần có các cột features giống với dataset training
    - Hệ thống sẽ xử lý và trả về kết quả cho tất cả giao dịch
    - Có thể download kết quả dưới dạng CSV
    """)
    
    # File upload
    uploaded_file = st.file_uploader(
    "Chọn file CSV để upload", 
    type=['csv'],
    accept_multiple_files=False, )    
    
    if uploaded_file is not None:
        # Kiểm tra kích thước file
        file_size = uploaded_file.size  # Kích thước tính bằng bytes
        
        if file_size > 300 * 1000 * 1000:  # 300MB
            st.error("File quá lớn! Vui lòng chọn file nhỏ hơn 300MB")
        else:
            st.success(f"File size: {file_size / (1000*1000):.2f} MB")
            
        try:
            # Đọc file
            batch_data = pd.read_csv(uploaded_file)
            st.success(f"Đã upload file thành công: {len(batch_data)} giao dịch")
            
            # Hiển thị preview
            st.write("Preview Dữ Liệu")
            st.dataframe(batch_data.head(), use_container_width=True)
            
            # Kiểm tra columns
            st.write("Kiểm Tra Dữ Liệu")
            missing_features = []
            if app.feature_names:
                for feature in app.feature_names:
                    if feature not in batch_data.columns:
                        missing_features.append(feature)
            
            if missing_features:
                st.warning(f"Thiếu {len(missing_features)} features: {', '.join(missing_features[:5])}...")
                st.info("Hệ thống sẽ tự động thêm các features thiếu với giá trị mặc định")
            else:
                st.success("Tất cả features cần thiết đều có trong file")
            
            # Batch prediction button
            if st.button("Bắt Đầu Dự Đoán Hàng Loạt", type="primary", use_container_width=True):
                with st.spinner(f"Đang xử lý {len(batch_data)} giao dịch..."):
                    start_time = time.time()
                    
                    try:
                        from models.train_models import FraudDetectionTrainer
                        trainer = FraudDetectionTrainer()
                        trainer.models = app.models
                        trainer.feature_names = app.feature_names
                        trainer.scaler = app.scaler
                        
                        # Chuẩn bị features
                        features_df = app.prepare_features_for_prediction(batch_data)
                        
                        if features_df is not None:
                            # Thực hiện batch prediction
                            results = []
                            progress_bar = st.progress(0)
                            
                            for i, (idx, row) in enumerate(batch_data.iterrows()):
                                # Tạo transaction data
                                transaction_data = row.to_dict()
                                single_features = app.prepare_features_for_prediction(transaction_data)
                                
                                if single_features is not None:
                                    ensemble_result = trainer.predict_ensemble(single_features)
                                    
                                    results.append({
                                        'Transaction_ID': transaction_data.get('transaction_id', f'TXN_{idx}'),
                                        'Amount': transaction_data.get('Amount', 0),
                                        'Prediction': 'Fraud' if ensemble_result['predictions'][0] == -1 else 'Normal',
                                        'Confidence': ensemble_result['confidence_scores'][0],
                                        'Fraud_Votes': ensemble_result['model_votes']['fraud_votes'][0],
                                        'Normal_Votes': ensemble_result['model_votes']['normal_votes'][0],
                                        'Total_Models': ensemble_result['model_votes']['total_models']
                                    })
                                
                                # Update progress
                                progress_bar.progress((i + 1) / len(batch_data))
                            
                            total_time = time.time() - start_time
                            
                            # Hiển thị kết quả
                            results_df = pd.DataFrame(results)
                            st.success(f"Hoàn thành! Đã xử lý {len(results_df)} giao dịch trong {total_time:.2f}s")
                            
                            # Thống kê kết quả
                            fraud_count = len(results_df[results_df['Prediction'] == 'Fraud'])
                            normal_count = len(results_df[results_df['Prediction'] == 'Normal'])
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Tổng giao dịch", len(results_df))
                            with col2:
                                st.metric("Giao dịch gian lận", fraud_count)
                            with col3:
                                st.metric("Giao dịch bình thường", normal_count)
                            
                            # Hiển thị kết quả chi tiết
                            st.write("Kết Quả Chi Tiết")
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Visualization
                            st.write("Phân Phối Kết Quả")
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                # Prediction distribution
                                fig = px.pie(results_df, names='Prediction', 
                                           title='Phân Phối Dự Đoán')
                                st.plotly_chart(fig, use_container_width=True)
                            
                            with col2:
                                # Confidence distribution
                                fig = px.histogram(results_df, x='Confidence',
                                                title='Phân Phối Độ Tin Cậy',
                                                nbins=20)
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Download button
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="Download Kết Quả (CSV)",
                                data=csv,
                                file_name=f"batch_prediction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                            
                        else:
                            st.error("Không thể chuẩn bị features cho batch prediction")
                            
                    except Exception as e:
                        st.error(f"Lỗi trong quá trình batch prediction: {e}")
        
        except Exception as e:
            st.error(f"Lỗi đọc file: {e}")

def show_performance(app):
    """Model performance evaluation"""
    st.header("Đánh Giá Hiệu Suất Mô Hình")
    
    if not app.models:
        st.warning("Vui lòng huấn luyện mô hình trước khi xem đánh giá hiệu suất.")
        return
    
    st.info("So sánh hiệu suất của các thuật toán phát hiện bất thường")
    
    try:
        from models.train_models import FraudDetectionTrainer
        trainer = FraudDetectionTrainer()
        trainer.models = app.models
        trainer.feature_names = app.feature_names
        trainer.scaler = app.scaler
        trainer.training_times = {}  # Khởi tạo training_times
        
        # Lấy training times từ models đã load
        if hasattr(app, 'models') and app.models:
            for model_name in app.models.keys():
                # Giả lập training times cho demo
                if model_name == 'IsolationForest':
                    trainer.training_times[model_name] = 1.1
                elif model_name == 'LocalOutlierFactor':
                    trainer.training_times[model_name] = 124.6
                elif model_name == 'OneClassSVM':
                    trainer.training_times[model_name] = 0.1
        
        # Evaluate models
        with st.spinner("Đang đánh giá hiệu suất mô hình..."):
            evaluation_results = trainer.evaluate_models(app.data, app.models)
        
        if evaluation_results:
            # Display results table
            st.subheader("Bảng Hiệu Suất")
            
            results_df = pd.DataFrame.from_dict(evaluation_results, orient='index')
            
            # Hiển thị bảng với style
            styled_df = results_df.style.format({
                'Precision': '{:.4f}',
                'Recall': '{:.4f}', 
                'F1-Score': '{:.4f}',
                'AUC': '{:.4f}',
                'Training Time': '{:.2f}s'
            }).highlight_max(subset=['Precision', 'Recall', 'F1-Score', 'AUC'], color='lightgreen')\
              .highlight_min(subset=['Training Time'], color='lightcoral')
            
            st.dataframe(styled_df, use_container_width=True)
            
            # Visualizations
            st.subheader("Biểu Đồ So Sánh")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Precision-Recall comparison
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=results_df.index,
                    y=results_df['Precision'],
                    name='Precision',
                    marker_color='blue'
                ))
                fig.add_trace(go.Bar(
                    x=results_df.index,
                    y=results_df['Recall'],
                    name='Recall',
                    marker_color='orange'
                ))
                fig.update_layout(
                    title='So Sánh Precision và Recall',
                    xaxis_title='Mô Hình',
                    yaxis_title='Score',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # F1-Score và AUC comparison
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=results_df.index,
                    y=results_df['F1-Score'],
                    name='F1-Score',
                    marker_color='green'
                ))
                fig.add_trace(go.Bar(
                    x=results_df.index,
                    y=results_df['AUC'],
                    name='AUC',
                    marker_color='red'
                ))
                fig.update_layout(
                    title='So Sánh F1-Score và AUC',
                    xaxis_title='Mô Hình',
                    yaxis_title='Score',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Training time comparison
            st.subheader("Thời Gian Huấn Luyện")
            
            fig = px.bar(
                results_df.reset_index(),
                x='index',
                y='Training Time',
                title='Thời Gian Huấn Luyện Theo Mô Hình',
                labels={'index': 'Mô Hình', 'Training Time': 'Thời Gian (s)'},
                color='Training Time',
                color_continuous_scale='Viridis'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Phân tích kết quả
            st.subheader("Phân Tích Hiệu Suất")
            
            # Tìm model tốt nhất cho từng metric
            best_precision = results_df['Precision'].idxmax()
            best_recall = results_df['Recall'].idxmax()
            best_f1 = results_df['F1-Score'].idxmax()
            best_auc = results_df['AUC'].idxmax()
            fastest = results_df['Training Time'].idxmin()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Model Tốt Nhất Theo Metric:**")
                st.write(f"- **Precision**: {best_precision} ({results_df.loc[best_precision, 'Precision']:.4f})")
                st.write(f"- **Recall**: {best_recall} ({results_df.loc[best_recall, 'Recall']:.4f})")
                st.write(f"- **F1-Score**: {best_f1} ({results_df.loc[best_f1, 'F1-Score']:.4f})")
                st.write(f"- **AUC**: {best_auc} ({results_df.loc[best_auc, 'AUC']:.4f})")
                st.write(f"- **Nhanh Nhất**: {fastest} ({results_df.loc[fastest, 'Training Time']:.2f}s)")
            
            with col2:
                st.write("**Khuyến Nghị:**")
                if best_f1 == best_auc:
                    st.success(f"**{best_f1}** là model tổng thể tốt nhất (F1-Score & AUC cao nhất)")
                else:
                    st.info(f"**{best_f1}** có F1-Score tốt nhất (cân bằng Precision & Recall)")
                    st.info(f"**{best_auc}** có AUC tốt nhất (phân loại tổng quát tốt)")
                
                if fastest != best_f1 and fastest != best_auc:
                    st.warning(f"**{fastest}** training nhanh nhất, phù hợp cho real-time")
    
    except Exception as e:
        st.error(f"Lỗi trong đánh giá hiệu suất: {e}")
        st.info("Thử huấn luyện lại models hoặc kiểm tra dữ liệu đầu vào")

def show_real_time_monitoring(app):
    """Real-time monitoring dashboard"""
    st.header("Real-time Monitoring Dashboard")
    
    if not app.models:
        st.warning("Vui lòng huấn luyện mô hình trước khi sử dụng monitoring.")
        return
    
    st.info("Theo dõi hoạt động hệ thống và phát hiện gian lận trong thời gian thực")
    
    # Tạo dữ liệu mô phỏng real-time nếu chưa có lịch sử
    if not app.prediction_history:
        st.warning("Chưa có dữ liệu monitoring. Vui lòng sử dụng chức năng phát hiện gian lận trước.")
        
        # Tạo dữ liệu mẫu cho demo
        if st.button("Tạo Dữ Liệu Mẫu Cho Demo"):
            import random
            
            # Tạo 50 bản ghi mẫu
            for i in range(50):
                timestamp = datetime.now() - timedelta(minutes=random.randint(1, 120))
                app.prediction_history.append({
                    'timestamp': timestamp,
                    'transaction_id': f'TXN_{1000 + i}',
                    'amount': random.uniform(10, 1000),
                    'prediction': 'Fraud' if random.random() < 0.1 else 'Normal',
                    'confidence': random.uniform(0.7, 0.99),
                    'fraud_votes': random.randint(0, 3),
                    'normal_votes': random.randint(0, 3)
                })
            st.success("Đã tạo 50 bản ghi mẫu cho demo!")
    
    if app.prediction_history:
        # Chuyển lịch sử thành DataFrame
        history_df = pd.DataFrame(app.prediction_history)
        history_df = history_df.sort_values('timestamp')
        
        # Key metrics
        st.subheader("Thống Kê Thời Gian Thực")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_predictions = len(history_df)
            st.metric("Tổng Dự Đoán", total_predictions)
        
        with col2:
            fraud_predictions = len(history_df[history_df['prediction'] == 'Fraud'])
            st.metric("Gian Lận Phát Hiện", fraud_predictions)
        
        with col3:
            fraud_rate = (fraud_predictions / total_predictions * 100) if total_predictions > 0 else 0
            st.metric("Tỷ Lệ Gian Lận", f"{fraud_rate:.1f}%")
        
        with col4:
            avg_confidence = history_df['confidence'].mean()
            st.metric("Độ Tin Cậy TB", f"{avg_confidence:.1%}")
        
        # Visualizations
        st.subheader("Biểu Đồ Monitoring")
        
        tab1, tab2, tab3 = st.tabs(["Theo Thời Gian", "Phân Phối", "Cảnh Báo"])
        
        with tab1:
            # Time series of predictions
            history_df['time_minutes'] = [(ts - history_df['timestamp'].min()).total_seconds() / 60 
                                        for ts in history_df['timestamp']]
            
            fig = px.scatter(history_df, x='time_minutes', y='amount',
                           color='prediction',
                           color_discrete_map={'Normal': 'green', 'Fraud': 'red'},
                           size='confidence',
                           title='Giao Dịch Theo Thời Gian',
                           labels={'time_minutes': 'Thời Gian (phút)', 'amount': 'Số Tiền ($)'})
            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            col1, col2 = st.columns(2)
            
            with col1:
                # Prediction distribution
                fig = px.pie(history_df, names='prediction',
                           title='Phân Phối Dự Đoán')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Amount distribution by prediction
                fig = px.box(history_df, x='prediction', y='amount',
                           title='Phân Phối Số Tiền Theo Loại Giao Dịch')
                st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            # Hiển thị các cảnh báo gian lận gần đây
            fraud_alerts = history_df[history_df['prediction'] == 'Fraud'].tail(10)
            
            if not fraud_alerts.empty:
                st.write("Cảnh Báo Gian Lận Gần Đây")
                
                for _, alert in fraud_alerts.iterrows():
                    with st.container():
                        col1, col2, col3 = st.columns([2, 1, 1])
                        with col1:
                            st.error(f"**{alert['transaction_id']}** - ${alert['amount']:.2f}")
                        with col2:
                            st.write(f"Độ tin cậy: {alert['confidence']:.1%}")
                        with col3:
                            st.write(alert['timestamp'].strftime("%H:%M:%S"))
                        st.divider()
            else:
                st.info("Không có cảnh báo gian lận gần đây")
        
        # Download monitoring data
        st.subheader("Export Dữ Liệu")
        
        if st.button("Download Lịch Sử Dự Đoán"):
            csv = history_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"monitoring_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()