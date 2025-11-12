import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import joblib
import warnings
import time
import os
import sys

os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Giới hạn số CPU cores

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from preprocessing import DataPreprocessor

# Tắt warnings
warnings.filterwarnings('ignore')

class FraudDetectionTrainer:
    def __init__(self):
        self.models = {}
        self.preprocessor = DataPreprocessor()
        self.training_times = {}
        self.feature_names = []
        self.scaler = StandardScaler()
    
    def train_models(self, data, models_config, test_size=0.2, sample_size=None):
        """Train multiple anomaly detection models với fix lỗi indexing"""
        try:
            # TỐI ƯU QUAN TRỌNG: Giảm kích thước dataset cho training
            if sample_size and sample_size < len(data):
                data = resample(data, n_samples=sample_size, random_state=42, stratify=data['Class'])
                print(f"Using sampled data: {len(data):,} transactions") # type: ignore
            elif len(data) > 10000:  # Tự động giảm kích thước nếu dataset quá lớn
                sample_size = min(10000, len(data))
                data = resample(data, n_samples=sample_size, random_state=42, stratify=data['Class'])
                print(f"Tự động giảm dataset: {len(data):,} transactions để tăng tốc training") # type: ignore
            
            # Prepare features - Xử lý cả numpy array và DataFrame
            X, y = self.preprocessor.prepare_features(data)
            
            # Chuyển đổi numpy array thành DataFrame nếu cần
            if isinstance(X, np.ndarray):
                # Tạo feature names nếu không có
                if hasattr(self.preprocessor, 'get_feature_names'):
                    self.feature_names = self.preprocessor.get_feature_names()
                else:
                    # Sử dụng feature names từ data gốc (trừ 'Class')
                    self.feature_names = [col for col in data.columns if col != 'Class'] # type: ignore
                    # Nếu vẫn không có, tạo feature names mặc định
                    if len(self.feature_names) != X.shape[1]:
                        self.feature_names = [f'V{i}' for i in range(X.shape[1])]
                
                X = pd.DataFrame(X, columns=self.feature_names)
            else:
                # Nếu X đã là DataFrame, lấy feature names
                self.feature_names = list(X.columns)
                # Reset index để đảm bảo consistency
                X = X.reset_index(drop=True)
            
            # Đảm bảo y cũng là Series với index phù hợp
            if isinstance(y, (pd.Series, pd.DataFrame)):
                y = y.reset_index(drop=True)
            else:
                y = pd.Series(y).reset_index(drop=True)
            
            print(f"Features used for training: {len(self.feature_names)} features\n") # type: ignore
            
            # Chuẩn hóa features
            X_scaled = self.scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=self.feature_names)
            
            # Sử dụng train_test_split trực tiếp
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=test_size, random_state=42, stratify=y
            )
            
            # Reset index sau khi split
            X_train = X_train.reset_index(drop=True)
            X_test = X_test.reset_index(drop=True)
            y_train = y_train.reset_index(drop=True)
            y_test = y_test.reset_index(drop=True)
            
            # Get normal data for unsupervised training - ĐÃ SỬA LỖI INDEXING
            X_train_normal = X_train[y_train == 0]
            
            print("Bắt đầu huấn luyện mô hình...\n")
            
            # Train selected models
            if 'IsolationForest' in models_config:
                print("Training Isolation Forest...\n")
                start_time = time.time()
                
                iso_forest = IsolationForest(
                    n_estimators=models_config['IsolationForest'].get('n_estimators', 100),
                    max_samples=min(256, len(X_train)),
                    contamination=models_config['IsolationForest'].get('contamination', 0.01),
                    random_state=42,
                    verbose=0,
                    n_jobs=2
                )
                iso_forest.fit(X_train)
                self.models['IsolationForest'] = iso_forest
                self.training_times['IsolationForest'] = time.time() - start_time
                print(f"- Thời gian huấn luyện: {self.training_times['IsolationForest']:.2f}s\n")
            
            if 'LocalOutlierFactor' in models_config:
                print("Training Local Outlier Factor...\n")
                start_time = time.time()
                
                # TỐI ƯU QUAN TRỌNG CHO LOF: Giảm dataset và tham số
                lof_sample_size = min(2000, len(X_train_normal))  # CHỈ dùng 2000 samples cho LOF
                if len(X_train_normal) > lof_sample_size:
                    X_train_lof = resample(X_train_normal, n_samples=lof_sample_size, random_state=42)
                    print(f"- Using {lof_sample_size} samples for LOF training (tối ưu tốc độ)\n")
                else:
                    X_train_lof = X_train_normal
                
                # Tối ưu tham số LOF
                n_neighbors = min(10, len(X_train_lof) // 20)  # type: ignore # Giảm số neighbors
                if n_neighbors < 5:
                    n_neighbors = 5
                
                # Sử dụng algorithm hiệu quả hơn
                lof = LocalOutlierFactor(
                    n_neighbors=n_neighbors,
                    contamination=models_config['LocalOutlierFactor'].get('contamination', 0.01),
                    novelty=True,
                    n_jobs=2,
                    algorithm='ball_tree',  # Sử dụng ball_tree cho hiệu suất tốt hơn
                    leaf_size=30,  # Tối ưu leaf_size
                    metric='euclidean'  # Sử dụng Euclidean cho đơn giản
                )
                
                print(f"Training LOF với {len(X_train_lof)} samples, {n_neighbors} neighbors...\n") # type: ignore
                lof.fit(X_train_lof) # type: ignore
                self.models['LocalOutlierFactor'] = lof
                self.training_times['LocalOutlierFactor'] = time.time() - start_time
                print(f"- Thời gian huấn luyện: {self.training_times['LocalOutlierFactor']:.2f}s\n")
            
            if 'OneClassSVM' in models_config:
                print("Training One-Class SVM...\n")
                start_time = time.time()
                
                svm_sample_size = min(5000, len(X_train_normal))
                if len(X_train_normal) > svm_sample_size:
                    X_train_svm = resample(X_train_normal, n_samples=svm_sample_size, random_state=42)
                    print(f"- Using {svm_sample_size} samples for SVM training\n")
                else:
                    X_train_svm = X_train_normal
                
                oc_svm = OneClassSVM(
                    nu=models_config['OneClassSVM'].get('nu', 0.05),
                    kernel='rbf',
                    gamma='scale',
                    cache_size=1000,
                    verbose=False,
                    max_iter=1000
                )
                
                print("Đang training SVM...\n")
                oc_svm.fit(X_train_svm) # type: ignore
                
                self.models['OneClassSVM'] = oc_svm
                self.training_times['OneClassSVM'] = time.time() - start_time
                print(f"- Thời gian huấn luyện: {self.training_times['OneClassSVM']:.2f}s\n")
            
            # Save models
            model_data = {
                'models': self.models,
                'training_times': self.training_times,
                'feature_names': self.feature_names,
                'scaler': self.scaler,
                'n_features': X.shape[1]
            }
            
            os.makedirs('models', exist_ok=True)
            joblib.dump(model_data, 'models/model.pkl')
            
            print(f"Đã huấn luyện thành công {len(self.models)} mô hình\n")
            print(f"- Số features: {X.shape[1]}\n")
            
            # Hiển thị thời gian training tổng quan
            total_time = sum(self.training_times.values())
            print(f"- Thời gian training tổng quan: {total_time:.2f}s")
            
            return self.models
            
        except Exception as e:
            print(f"Lỗi trong quá trình huấn luyện: {e}")
            import traceback
            print(f"Chi tiết lỗi: {traceback.format_exc()}")
            return None
    
    def train_fast_version(self, data, sample_size=5000):
        """Phiên bản training nhanh cho demo - bỏ qua SVM"""
        print("Khởi chạy FAST TRAINING mode...")
        
        # Sample data nhỏ
        if sample_size < len(data):
            data = resample(data, n_samples=sample_size, random_state=42, stratify=data['Class'])
        
        # Chỉ train các model nhanh, bỏ SVM
        models_config = {
            'IsolationForest': {
                'n_estimators': 50,
                'contamination': 0.01
            },
            'LocalOutlierFactor': {
                'n_neighbors': 15,
                'contamination': 0.01
            }
            # Bỏ One-Class SVM để tăng tốc
        }
        
        return self.train_models(data, models_config)
    
    def evaluate_models(self, data, models):
        """Evaluate model performance - ĐÃ SỬA LỖI"""
        try:
            # Prepare features - Sử dụng cùng feature names như training
            X, y = self.preprocessor.prepare_features(data)
            
            # Xử lý cả numpy array và DataFrame
            if isinstance(X, np.ndarray):
                X = pd.DataFrame(X, columns=self.feature_names)
            else:
                X = X.reset_index(drop=True)
            
            # Đảm bảo y là Series với index phù hợp
            if isinstance(y, (pd.Series, pd.DataFrame)):
                y = y.reset_index(drop=True)
            else:
                y = pd.Series(y).reset_index(drop=True)
            
            # Chuẩn hóa features
            if hasattr(self, 'scaler') and self.scaler is not None:
                X_scaled = self.scaler.transform(X)
                X = pd.DataFrame(X_scaled, columns=X.columns)
            
            # Đảm bảo feature consistency
            if hasattr(self, 'feature_names') and self.feature_names:
                X = X[self.feature_names]
            
            # Split data - Sử dụng tỷ lệ test_size cố định
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Reset index sau khi split
            X_test = X_test.reset_index(drop=True)
            y_test = y_test.reset_index(drop=True)
            
            results = {}
            
            for name, model in models.items():
                print(f"Đánh giá mô hình {name}...")
                
                try:
                    # Predict anomalies
                    if name == 'LocalOutlierFactor':
                        predictions = model.predict(X_test)
                        # Convert predictions: 1 for normal, -1 for anomaly
                        predictions = np.where(predictions == 1, 0, 1)
                    else:
                        predictions = model.predict(X_test)
                        # Convert predictions: 1 for normal, -1 for anomaly
                        predictions = np.where(predictions == 1, 0, 1)
                    
                    # Calculate metrics
                    precision = precision_score(y_test, predictions, zero_division=0)
                    recall = recall_score(y_test, predictions, zero_division=0)
                    f1 = f1_score(y_test, predictions, zero_division=0)
                    
                    # Calculate AUC-ROC
                    try:
                        if hasattr(model, 'decision_function'):
                            scores = model.decision_function(X_test)
                            # Convert to positive scores for anomalies
                            scores = -scores  # Lower scores = more anomalous
                        elif hasattr(model, 'score_samples'):
                            scores = model.score_samples(X_test)
                            scores = -scores  # Lower scores = more anomalous
                        else:
                            scores = predictions
                        
                        auc = roc_auc_score(y_test, scores) if len(np.unique(scores)) > 1 else 0.5
                    except:
                        auc = 0.5  # Default value if AUC calculation fails
                    
                    results[name] = {
                        'Precision': round(precision, 4), # type: ignore
                        'Recall': round(recall, 4), # type: ignore
                        'F1-Score': round(f1, 4), # type: ignore
                        'AUC': round(auc, 4),
                        'Training Time': round(self.training_times.get(name, 0), 2)
                    }
                    
                    print(f"  - Precision: {precision:.4f}")
                    print(f"  - Recall: {recall:.4f}")
                    print(f"  - F1-Score: {f1:.4f}")
                    print(f"  - AUC: {auc:.4f}")
                    print(f"  - Training Time: {self.training_times.get(name, 0):.2f}s")
                    
                except Exception as e:
                    print(f"  - Lỗi đánh giá {name}: {e}")
                    results[name] = {
                        'Precision': 0,
                        'Recall': 0,
                        'F1-Score': 0,
                        'AUC': 0,
                        'Training Time': self.training_times.get(name, 0)
                    }
            
            return results
            
        except Exception as e:
            print(f"Lỗi trong quá trình đánh giá: {e}")
            import traceback
            print(f"Chi tiết lỗi: {traceback.format_exc()}")
            return None

    def predict_ensemble(self, features_df):
        """
        Dự đoán sử dụng ensemble voting từ tất cả models
        Trả về: prediction, confidence_score, model_votes
        """
        try:
            if not self.models:
                raise ValueError("No models available for prediction")
            
            # Đảm bảo features_df là DataFrame
            if not isinstance(features_df, pd.DataFrame):
                if isinstance(features_df, np.ndarray):
                    features_df = pd.DataFrame(features_df, columns=self.feature_names)
                elif isinstance(features_df, dict):
                    features_df = pd.DataFrame([features_df])
            
            # Đảm bảo features có cùng thứ tự như training
            if hasattr(self, 'feature_names') and self.feature_names:
                # Thêm các features missing
                for feature in self.feature_names:
                    if feature not in features_df.columns:
                        features_df[feature] = 0.0
                features_df = features_df[self.feature_names]
            
            # Chuẩn hóa features
            features_scaled = self.scaler.transform(features_df)
            features_scaled = pd.DataFrame(features_scaled, columns=self.feature_names)
            
            model_predictions = {}
            model_scores = {}
            
            for name, model in self.models.items():
                try:
                    if hasattr(model, 'decision_function'):
                        scores = model.decision_function(features_scaled)
                        predictions = model.predict(features_scaled)
                    elif hasattr(model, 'score_samples'):
                        scores = model.score_samples(features_scaled)
                        predictions = model.predict(features_scaled)
                    else:
                        predictions = model.predict(features_scaled)
                        scores = predictions
                    
                    # Chuẩn hóa scores: âm = gian lận, dương = bình thường
                    if name == 'IsolationForest' or name == 'LocalOutlierFactor':
                        scores = -scores  # Đảo ngược để score cao = gian lận
                    
                    model_predictions[name] = predictions
                    model_scores[name] = scores
                    
                except Exception as e:
                    print(f"Lỗi prediction với {name}: {e}")
                    continue
            
            if not model_predictions:
                raise ValueError("No models produced valid predictions")
            
            # Ensemble voting
            all_predictions = np.array(list(model_predictions.values()))
            
            # Đếm votes: -1 = gian lận, 1 = bình thường
            fraud_votes = np.sum(all_predictions == -1, axis=0)
            normal_votes = np.sum(all_predictions == 1, axis=0)
            
            # Final prediction dựa trên majority vote
            final_predictions = np.where(fraud_votes > normal_votes, -1, 1)
            
            # Confidence score dựa trên tỷ lệ votes
            total_votes = len(model_predictions)
            confidence_scores = np.maximum(fraud_votes, normal_votes) / total_votes
            
            # Feature importance approximation (cho XAI)
            feature_importance = self._calculate_feature_importance(features_scaled, model_scores)
            
            return {
                'predictions': final_predictions,
                'confidence_scores': confidence_scores,
                'model_votes': {
                    'fraud_votes': fraud_votes,
                    'normal_votes': normal_votes,
                    'total_models': total_votes
                },
                'individual_predictions': model_predictions,
                'feature_importance': feature_importance
            }
            
        except Exception as e:
            print(f"Lỗi ensemble prediction: {e}")
            raise

    def _calculate_feature_importance(self, features_df, model_scores):
        """
        Tính toán feature importance approximation cho XAI
        Sử dụng permutation importance đơn giản
        """
        try:
            # Lấy baseline score từ model đầu tiên
            first_model_scores = list(model_scores.values())[0]
            baseline_score = np.mean(first_model_scores)
            
            importance_scores = {}
            
            for feature in features_df.columns:
                # Permute feature và tính score change
                temp_df = features_df.copy()
                temp_df[feature] = np.random.permutation(temp_df[feature])
                
                # Tính score với feature bị permute
                permuted_scores = list(self.models.values())[0].decision_function(temp_df)
                permuted_score = np.mean(permuted_scores)
                
                # Importance = |change in score|
                importance_scores[feature] = abs(baseline_score - permuted_score)
            
            # Chuẩn hóa importance scores
            total_importance = sum(importance_scores.values())
            if total_importance > 0:
                importance_scores = {k: v/total_importance for k, v in importance_scores.items()}
            
            return importance_scores
            
        except Exception as e:
            print(f"Không thể tính feature importance: {e}")
            return {}

def main():
    """Main function for standalone training"""
    print("=== HỆ THỐNG HUẤN LUYỆN MÔ HÌNH PHÁT HIỆN GIAN LẬN ===\n")
    
    # Initialize trainer
    trainer = FraudDetectionTrainer()
    
    # Create sample data
    print("1. Tạo dữ liệu mẫu...")
    data = trainer.preprocessor.create_sample_data(5000)
    print(f"   - Kích thước dữ liệu: {data.shape}")
    print(f"   - Số giao dịch gian lận: {data['Class'].sum()}")
    print(f"   - Tỷ lệ gian lận: {data['Class'].mean()*100:.2f}%\n")
    
    # Define models configuration
    models_config = {
        'IsolationForest': {
            'n_estimators': 100,
            'contamination': 0.01
        },
        'LocalOutlierFactor': {
            'n_neighbors': 10,
            'contamination': 0.01
        },
        'OneClassSVM': {
            'nu': 0.05
        }
    }
    
    # Train models
    print("2. Huấn luyện mô hình...")
    trained_models = trainer.train_models(data, models_config, sample_size=5000)
    
    if trained_models:
        # Evaluate models
        print("\n3. Đánh giá hiệu suất...")
        results = trainer.evaluate_models(data, trained_models)
        
        if results:
            print("\n=== KẾT QUẢ ĐÁNH GIÁ ===")
            
            # Hiển thị kết quả dạng bảng đẹp hơn
            print("\n{:<20} {:<10} {:<10} {:<10} {:<10} {:<10}".format(
                "Model", "Precision", "Recall", "F1-Score", "AUC", "Time(s)"))
            print("-" * 70)
            
            for model_name, metrics in results.items():
                print("{:<20} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.4f} {:<10.2f}".format(
                    model_name,
                    metrics['Precision'],
                    metrics['Recall'], 
                    metrics['F1-Score'],
                    metrics['AUC'],
                    metrics['Training Time']
                ))
            
            # Phân tích kết quả
            print("\n=== PHÂN TÍCH HIỆU SUẤT ===")
            best_f1 = max(results.items(), key=lambda x: x[1]['F1-Score'])
            best_auc = max(results.items(), key=lambda x: x[1]['AUC'])
            fastest = min(results.items(), key=lambda x: x[1]['Training Time'])
            
            print(f"   - Best F1-Score: {best_f1[0]} ({best_f1[1]['F1-Score']:.4f})")
            print(f"   - Best AUC: {best_auc[0]} ({best_auc[1]['AUC']:.4f})")
            print(f"   - Fastest Training: {fastest[0]} ({fastest[1]['Training Time']:.2f}s)")
    
    print("\nHoàn thành!")

if __name__ == "__main__":
    main()