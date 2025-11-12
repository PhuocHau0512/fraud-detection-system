import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class VisualizationUtils:
    def __init__(self):
        self.color_scheme = {
            'normal': '#2ecc71',
            'fraud': '#e74c3c',
            'background': '#f8f9fa'
        }
    
    def plot_fraud_distribution(self, data):
        """Plot fraud vs normal transaction distribution"""
        fraud_count = data['Class'].sum()
        normal_count = len(data) - fraud_count
        
        fig = px.pie(
            names=['Giao dịch bình thường', 'Giao dịch gian lận'],
            values=[normal_count, fraud_count],
            title='Phân Phối Giao Dịch',
            color_discrete_sequence=[self.color_scheme['normal'], self.color_scheme['fraud']]
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(
            showlegend=True,
            annotations=[dict(text=f'Tổng: {len(data):,}', x=0.5, y=0.5, font_size=20, showarrow=False)]
        )
        
        return fig
    
    def plot_amount_distribution(self, data):
        """Plot transaction amount distribution by class"""
        fig = px.histogram(
            data, 
            x='Amount', 
            color='Class',
            title='Phân Phối Số Tiền Giao Dịch Theo Loại',
            color_discrete_sequence=[self.color_scheme['normal'], self.color_scheme['fraud']],
            nbins=50,
            log_y=True
        )
        
        fig.update_layout(
            xaxis_title="Số tiền ($)",
            yaxis_title="Số lượng giao dịch (log scale)",
            legend_title="Loại giao dịch"
        )
        
        return fig
    
    def plot_correlation_matrix(self, data):
        """Plot correlation matrix for numerical features"""
        # Select only numerical features
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        corr_matrix = data[numerical_cols].corr()
        
        fig = px.imshow(
            corr_matrix,
            title='Ma Trận Tương Quan Giữa Các Đặc Trưng',
            aspect='auto',
            color_continuous_scale='RdBu_r',
            zmin=-1, 
            zmax=1
        )
        
        fig.update_layout(
            xaxis_title="Đặc trưng",
            yaxis_title="Đặc trưng"
        )
        
        return fig
    
    def plot_feature_distribution(self, data, feature_name):
        """Plot distribution of a specific feature by class"""
        fig = px.histogram(
            data,
            x=feature_name,
            color='Class',
            title=f'Phân Phối {feature_name} Theo Loại Giao Dịch',
            color_discrete_sequence=[self.color_scheme['normal'], self.color_scheme['fraud']],
            nbins=50,
            marginal='box'
        )
        
        fig.update_layout(
            xaxis_title=feature_name,
            yaxis_title="Số lượng",
            legend_title="Loại giao dịch"
        )
        
        return fig
    
    def plot_model_comparison(self, results_df, metrics):
        """Plot comparison of models across different metrics"""
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set3
        
        for i, metric in enumerate(metrics):
            if metric in results_df.columns:
                fig.add_trace(go.Bar(
                    name=metric,
                    x=results_df.index,
                    y=results_df[metric],
                    marker_color=colors[i % len(colors)]
                ))
        
        fig.update_layout(
            title='So Sánh Hiệu Suất Mô Hình',
            xaxis_title="Mô hình",
            yaxis_title="Điểm số",
            barmode='group'
        )
        
        return fig
    
    def create_risk_gauge(self, risk_score):
        """Create a risk gauge chart for fraud detection results"""
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = risk_score * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Điểm Rủi Ro Gian Lận"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "red" if risk_score > 0.5 else "green"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 70
                }
            }
        ))
        
        return fig
    
    def plot_time_series_analysis(self, data):
        """Plot time series analysis of transactions"""
        if 'Time' not in data.columns:
            return None
            
        # Convert time to hours
        data['Hour'] = data['Time'] // 3600
        
        hourly_stats = data.groupby('Hour').agg({
            'Amount': ['count', 'mean'],
            'Class': 'sum'
        }).round(2)
        
        hourly_stats.columns = ['Transaction_Count', 'Average_Amount', 'Fraud_Count']
        hourly_stats = hourly_stats.reset_index()
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Số Lượng Giao Dịch Theo Giờ', 'Giao Dịch Gian Lận Theo Giờ')
        )
        
        fig.add_trace(
            go.Scatter(x=hourly_stats['Hour'], y=hourly_stats['Transaction_Count'],
                      mode='lines', name='Tổng giao dịch'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=hourly_stats['Hour'], y=hourly_stats['Fraud_Count'],
                      mode='lines', name='Giao dịch gian lận', line=dict(color='red')),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=True)
        fig.update_xaxes(title_text="Giờ", row=2, col=1)
        fig.update_yaxes(title_text="Số lượng giao dịch", row=1, col=1)
        fig.update_yaxes(title_text="Số lượng gian lận", row=2, col=1)
        
        return fig