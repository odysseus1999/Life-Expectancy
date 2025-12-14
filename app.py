"""
Life Expectancy Prediction Web App using NiceGUI
Modern, Beautiful UI for Model Deployment
"""

from nicegui import ui, app
import pickle
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
from datetime import datetime

app.add_static_files('/static', 'static')
# ============================================================================
# Load Models
# ============================================================================

class ModelManager:
    """Manage multiple ML models"""

    def __init__(self):
        self.models = {}
        self.load_models()

        # Sanity check: same sample for all models
        if self.models:
            sample = pd.DataFrame([{
                'Year': 2015,
                'Infant_deaths': 11.1,
                'Under_five_deaths': 13.0,
                'Adult_mortality': 105.824,
                'Alcohol_consumption': 1.32,
                'Hepatitis_B': 97.0,
                'Measles': 65,
                'BMI': 27.8,
                'Polio': 97.0,
                'Diphtheria': 97,
                'Incidents_HIV': 0.08,
                'GDP_per_capita': 11006.0,
                'Population_mln': 78.53,
                'Thinness_ten_nineteen_years': 4.9,
                'Thinness_five_nine_years': 4.8,
                'Schooling': 7.8,
                'Economy_status_Developed': 0,
                'Economy_status_Developing': 1,
            }])
            for name, m in self.models.items():
                print('APP sanity', name, '->', float(m.predict(sample)[0]))

    def load_models(self):
        """Load all three models"""
        model_files = {
            
            'LightGBM': 'lightgbm_model_deploy.pkl',
            'CatBoost': 'catboost_model_deploy.pkl',
            'XGBoost': 'xgboost_model_deploy.pkl',
        }

        for name, filename in model_files.items():
            path = os.path.abspath(f'models/{filename}')
            print(f'Loading {name} from:', path)
            try:
                with open(path, 'rb') as f:
                    self.models[name] = pickle.load(f)
                print(f'✅ Loaded {name}')
            except Exception as e:
                print(f'❌ Failed to load {name}: {e}')

    def predict(self, model_name, features: pd.DataFrame):
        """Make prediction using specified model"""
        if model_name not in self.models:
            return None

        model = self.models[model_name]
        prediction = model.predict(features)
        return float(prediction[0])

    def predict_all(self, features: pd.DataFrame):
        """Get predictions from all models"""
        predictions = {}
        for name in self.models.keys():
            predictions[name] = self.predict(name, features)
        return predictions


# Initialize model manager
model_manager = ModelManager()


# ============================================================================
# Global State
# ============================================================================

class AppState:
    """Application state management"""

    def __init__(self):
        self.current_prediction = None
        self.all_predictions = {}
        self.prediction_history = []
        self.feature_values = {}


state = AppState()
result_container = None  # set in create_results_section

# mapping from model name to static image path
MODEL_IMAGES = {
    'XGBoost': '/static/xgboost-architecture.jpg',
    'LightGBM': '/static/lightgbm-leaf-wise-tree.jpg',
    'CatBoost': '/static/catboost-architecture.jpg',
}
# ============================================================================
# UI Components
# ============================================================================

def create_header():
    """Create application header"""
    with ui.header().classes('items-center justify-between'):
        ui.label('🏥 Life Expectancy Predictor').classes('text-2xl font-bold')
        ui.label('Group 13 ML System').classes('text-sm text-gray-400')


def create_sidebar():
    """Create sidebar with model selection"""
    with ui.left_drawer(bordered=True).classes('bg-blue-100'):
        ui.label('Model Selection').classes('text-xl font-bold mb-4')

        selected_model = ui.select(
            ['XGBoost', 'LightGBM', 'CatBoost'],
            label='Choose Model',
            value='XGBoost',
        ).classes('w-full')

        ui.separator()

        ui.label('📊 Model Info').classes('text-lg font-bold mt-4 mb-2')

        with ui.card().classes('w-full'):
           ui.label('XGBoost').classes('font-bold mb-1')
           ui.image('/static/xgboost-architecture.jpg').classes('w-full rounded-lg')

        with ui.card().classes('w-full mt-2'):
           ui.label('LightGBM').classes('font-bold mb-1')
           ui.image('/static/lightgbm-leaf-wise-tree.jpg').classes('w-full rounded-lg')

        with ui.card().classes('w-full mt-2'):
           ui.label('CatBoost').classes('font-bold mb-1')
           ui.image('/static/catboost-architecture.jpg').classes('w-full rounded-lg')


        return selected_model


def create_input_form(selected_model):
    """Create input form for features"""

    with ui.card().classes('w-full p-6'):
        ui.label('📝 Enter Patient/Country Data').classes('text-2xl font-bold mb-4')

        with ui.row().classes('w-full gap-4'):
            # Column 1: Demographics
            with ui.column().classes('flex-1'):
                ui.label('👥 Demographics').classes('text-lg font-bold mb-2')

                year = ui.number(
                    'Year',
                    value=2020,
                    min=2000,
                    max=2030,
                ).classes('w-full')

                population = ui.number(
                    'Population (millions)',
                    value=50.0,
                    min=0.1,
                    step=0.1,
                    format='%.1f',
                ).classes('w-full')

                schooling = ui.slider(
                    min=0,
                    max=20,
                    value=12,
                    step=0.5,
                ).props('label-always')
                ui.label('Years of Schooling').classes('text-sm')

                status = ui.select(
                    ['Developed', 'Developing'],
                    label='Country Status',
                    value='Developing',
                ).classes('w-full')

            # Column 2: Health Indicators
            with ui.column().classes('flex-1'):
                ui.label('🏥 Health Indicators').classes('text-lg font-bold mb-2')

                adult_mortality = ui.number(
                    'Adult Mortality (per 1000)',
                    value=150.0,
                    min=0,
                    step=1,
                ).classes('w-full')

                infant_deaths = ui.number(
                    'Infant Deaths (per 1000)',
                    value=20.0,
                    min=0,
                    step=0.1,
                ).classes('w-full')

                bmi = ui.slider(
                    min=10,
                    max=50,
                    value=25,
                    step=0.5,
                ).props('label-always')
                ui.label('Average BMI').classes('text-sm')

                hiv_aids = ui.number(
                    'HIV/AIDS (per 1000)',
                    value=1.0,
                    min=0,
                    step=0.1,
                ).classes('w-full')

            # Column 3: Economic & Vaccination
            with ui.column().classes('flex-1'):
                ui.label('💰 Economic & Vaccination').classes('text-lg font-bold mb-2')

                gdp = ui.number(
                    'GDP per Capita ($)',
                    value=6000,
                    min=0,
                    step=100,
                ).classes('w-full')

                health_exp = ui.number(
                    'Health Expenditure (% GDP)',
                    value=6.0,
                    min=0,
                    max=20,
                    step=0.1,
                ).classes('w-full')

                polio = ui.slider(
                    min=0,
                    max=100,
                    value=90,
                    step=1,
                ).props('label-always')
                ui.label('Polio Vaccination (%)').classes('text-sm')

                diphtheria = ui.slider(
                    min=0,
                    max=100,
                    value=88,
                    step=1,
                ).props('label-always')
                ui.label('Diphtheria Vaccination (%)').classes('text-sm')

        # Additional features in expandable section
        with ui.expansion('🔧 Advanced Features (Optional)').classes('w-full mt-4'):
            with ui.row().classes('w-full gap-4'):
                with ui.column().classes('flex-1'):
                    alcohol = ui.number(
                        'Alcohol (liters per capita)',
                        value=5.0,
                        min=0,
                        step=0.1,
                    ).classes('w-full')

                    measles = ui.number(
                        'Measles Cases (per 1000)',
                        value=100,
                        min=0,
                        step=10,
                    ).classes('w-full')

                with ui.column().classes('flex-1'):
                    hepatitis_b = ui.slider(
                        min=0,
                        max=100,
                        value=85,
                        step=1,
                    ).props('label-always')
                    ui.label('Hepatitis B Vaccination (%)').classes('text-sm')

                    under_five = ui.number(
                        'Under-5 Deaths (per 1000)',
                        value=25,
                        min=0,
                        step=1,
                    ).classes('w-full')

                with ui.column().classes('flex-1'):
                    thinness = ui.number(
                        'Thinness 10-19 years (%)',
                        value=5.0,
                        min=0,
                        max=30,
                        step=0.1,
                    ).classes('w-full')

                    income_comp = ui.slider(
                        min=0,
                        max=1,
                        value=0.65,
                        step=0.01,
                    ).props('label-always')
                    ui.label('Income Composition Index').classes('text-sm')

        ui.separator().classes('my-4')

        # Prediction buttons
        with ui.row().classes('w-full gap-2 justify-center'):
            ui.button(
                '🎯 Predict with Selected Model',
                on_click=lambda: make_prediction(
                    selected_model.value,
                    year.value, population.value, schooling.value,
                    adult_mortality.value, infant_deaths.value, bmi.value,
                    hiv_aids.value, gdp.value, health_exp.value,
                    polio.value, diphtheria.value, alcohol.value,
                    measles.value, hepatitis_b.value, under_five.value,
                    thinness.value, income_comp.value,
                ),
            ).classes('bg-blue-500 text-white px-8 py-3')

            ui.button(
                '📊 Compare All Models',
                on_click=lambda: compare_all_models(
                    year.value, population.value, schooling.value,
                    adult_mortality.value, infant_deaths.value, bmi.value,
                    hiv_aids.value, gdp.value, health_exp.value,
                    polio.value, diphtheria.value, alcohol.value,
                    measles.value, hepatitis_b.value, under_five.value,
                    thinness.value, income_comp.value,
                ),
            ).classes('bg-green-500 text-white px-8 py-3')


def create_results_section():
    """Create results display section"""

    global result_container
    result_container = ui.column().classes('w-full mt-6')
    return result_container


# ============================================================================
# Prediction Functions
# ============================================================================

def prepare_features(year, population, schooling, adultmortality, infantdeaths,
                     bmi, hivaids, gdp, healthexp, polio, diphtheria,
                     alcohol, measles, hepatitisb, underfive, thinness,
                     incomecomp) -> pd.DataFrame:
    features = pd.DataFrame({
        'Year': [year],
        'Infant_deaths': [infantdeaths],
        'Under_five_deaths': [underfive],
        'Adult_mortality': [adultmortality],
        'Alcohol_consumption': [alcohol],
        'Hepatitis_B': [hepatitisb],
        'Measles': [measles],
        'BMI': [bmi],
        'Polio': [polio],
        'Diphtheria': [diphtheria],
        'Incidents_HIV': [hivaids],
        'GDP_per_capita': [gdp],
        'Population_mln': [population],
        'Thinness_ten_nineteen_years': [thinness],
        'Thinness_five_nine_years': [thinness * 0.9],
        'Schooling': [schooling],
        'Economy_status_Developed': [1 if incomecomp >= 0.8 else 0],
        'Economy_status_Developing': [0 if incomecomp >= 0.8 else 1],
    })
    return features


def make_prediction(model_name, *args):
    """Make prediction with single model"""

    try:
        features = prepare_features(*args)
        prediction = model_manager.predict(model_name, features)
    except Exception as e:
        ui.notify(f'Error during prediction: {e}', type='negative')
        return

    if prediction is None:
        ui.notify('Error: Model not loaded!', type='negative')
        return

    state.current_prediction = prediction
    state.prediction_history.append({
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': model_name,
        'prediction': prediction,
    })

    display_single_result(model_name, prediction)
    ui.notify(f'Prediction completed: {prediction:.2f} years', type='positive')


def compare_all_models(*args):
    """Compare predictions from all models"""

    try:
        features = prepare_features(*args)
        print('FEATURE COLUMNS IN APP:', features.columns.tolist())
        print('FEATURE VALUES IN APP:', features.iloc[0].to_dict())
        predictions = model_manager.predict_all(features)
    except Exception as e:
        ui.notify(f'Error during prediction: {e}', type='negative')
        return

    if not predictions:
        ui.notify('Error: No models loaded!', type='negative')
        return

    state.all_predictions = predictions
    display_comparison_results(predictions)
    ui.notify('All models compared!', type='positive')


# ============================================================================
# Display Functions
# ============================================================================

def display_single_result(model_name, prediction):
    """Display single model prediction in a modern card"""
    global current_model_image
    result_container.clear()

    with result_container:
        # top card: text + algorithm diagram
        with ui.card().classes(
            'w-full p-8 rounded-2xl shadow-xl '
            'bg-gradient-to-r from-sky-500 via-indigo-500 to-purple-600 text-white'
        ):
            with ui.row().classes('w-full items-center justify-between'):
                # left side: text
                with ui.column().classes('gap-2 flex-1'):
                    ui.label('Life Expectancy Prediction').classes('text-3xl font-bold')
                    ui.label('Based on your current inputs').classes('text-sm opacity-80')
                    ui.label(f'Model: {model_name}').classes(
                        'inline-flex items-center px-3 py-1 rounded-full '
                        'bg-white/15 text-xs font-semibold'
                    )
                    ui.label(f'{prediction:.1f} years').classes('text-6xl font-extrabold')
                    ui.label('Predicted life expectancy').classes('text-sm opacity-80')

                # right side: model diagram
                with ui.column().classes('items-center justify-center flex-1'):
                    img_path = MODEL_IMAGES.get(model_name)
                    if img_path:
                        current_model_image = ui.image(img_path).classes(
                            'w-full max-h-69 object-contain rounded-lg bg-white/10'
                        )

        ui.separator().classes('my-4 border-white/30')

        # middle row: confidence and interpretation
        with ui.row().classes('w-full gap-6'):
            with ui.column().classes(
                'flex-1 p-4 rounded-xl bg-white/10 backdrop-blur-sm'
            ):
                ui.label('Confidence band (±2.5 years)').classes('text-sm font-semibold')
                ui.label(
                    f'{prediction-2.5:.1f} – {prediction+2.5:.1f} years'
                ).classes('text-2xl font-bold')
                ui.label(
                    'This is an illustrative interval, not a calibrated uncertainty estimate.'
                ).classes('text-xs opacity-80 mt-1')

            with ui.column().classes(
                'flex-1 p-4 rounded-xl bg-white/10 backdrop-blur-sm'
            ):
                ui.label('How to interpret this').classes('text-sm font-semibold mb-1')
                global_avg = 72.0
                diff = prediction - global_avg
                if diff >= 0:
                    ui.label(
                        f'Approximately {abs(diff):.1f} years above global average.'
                    ).classes('text-sm text-emerald-200')
                    ui.label('Indicates relatively favorable health conditions.').classes(
                        'text-xs opacity-80'
                    )
                else:
                    ui.label(
                        f'Approximately {abs(diff):.1f} years below global average.'
                    ).classes('text-sm text-amber-200')
                    ui.label('Signals potential room for public health improvement.').classes(
                        'text-xs opacity-80'
                    )

        # bottom row: buttons
        with ui.row().classes('mt-4 justify-end gap-3'):
            ui.button(
                'Run all models',
                icon='insights',
                on_click=lambda: ui.notify(
                    'Use the "📊 Compare All Models" button above.', type='info'
                ),
            ).props('outline color=white').classes('uppercase text-xs tracking-wide')

            ui.button(
                'Save snapshot',
                icon='download',
            ).props('flat color=white').classes('uppercase text-xs tracking-wide')


def display_comparison_results(predictions):
    """Display comparison of all models"""

    result_container.clear()

    with result_container:
        ui.label('📊 Model Comparison').classes('text-3xl font-bold mb-4')

        with ui.row().classes('w-full gap-4'):
            for model_name, pred_value in predictions.items():
                color = {
                    'XGBoost': 'blue',
                    'LightGBM': 'green',
                    'CatBoost': 'purple',
                }.get(model_name, 'gray')

                with ui.card().classes(f'flex-1 bg-{color}-50 border-l-4 border-{color}-500'):
                    ui.label(model_name).classes('text-xl font-bold')
                    ui.label(f'{pred_value:.1f}').classes(
                        f'text-5xl font-bold text-{color}-600'
                    )
                    ui.label('years').classes('text-lg text-gray-600')

        pred_values = list(predictions.values())
        avg_pred = float(np.mean(pred_values))
        std_pred = float(np.std(pred_values))

        with ui.card().classes('w-full mt-4 p-6 bg-gray-50'):
            ui.label('📈 Ensemble Statistics').classes('text-xl font-bold mb-4')

            with ui.row().classes('w-full gap-8'):
                with ui.column():
                    ui.label('Mean Prediction').classes('text-sm text-gray-600')
                    ui.label(f'{avg_pred:.2f} years').classes('text-3xl font-bold')

                with ui.column():
                    ui.label('Standard Deviation').classes('text-sm text-gray-600')
                    ui.label(f'{std_pred:.2f} years').classes('text-3xl font-bold')

                with ui.column():
                    ui.label('Range').classes('text-sm text-gray-600')
                    ui.label(
                        f'{min(pred_values):.1f} - {max(pred_values):.1f}'
                    ).classes('text-3xl font-bold')

                with ui.column():
                    ui.label('Agreement').classes('text-sm text-gray-600')
                    agreement = 'High' if std_pred < 1 else 'Moderate' if std_pred < 2 else 'Low'
                    color_class = 'text-green-600' if std_pred < 1 else 'text-orange-600'
                    ui.label(agreement).classes(f'text-3xl font-bold {color_class}')

        create_comparison_chart(predictions)


def create_comparison_chart(predictions):
    """Create Plotly chart for model comparison"""

    fig = go.Figure()

    models = list(predictions.keys())
    values = list(predictions.values())
    colors = ['#3B82F6', '#10B981', '#8B5CF6']

    fig.add_trace(go.Bar(
        x=models,
        y=values,
        marker_color=colors,
        text=[f'{v:.1f}' for v in values],
        textposition='outside',
        textfont=dict(size=16, color='black'),
    ))

    fig.update_layout(
        title='Life Expectancy Predictions by Model',
        xaxis_title='Model',
        yaxis_title='Predicted Life Expectancy (years)',
        height=400,
        showlegend=False,
    )

    ui.plotly(fig).classes('w-full')


# ============================================================================
# Main Application
# ============================================================================

@ui.page('/')
def main_page():
    """Main application page"""

    ui.add_head_html('''
        <style>
            .nicegui-content {
                padding: 2rem;
            }
        </style>
    ''')

    create_header()
    selected_model = create_sidebar()

    with ui.column().classes('w-full max-w-7xl mx-auto'):
        with ui.card().classes('w-full p-6 bg-gradient-to-r from-blue-50 to-purple-50'):
            ui.label('Welcome to Life Expectancy Predictor').classes('text-2xl font-bold mb-2')
            ui.label(
                'Enter demographic, health, and economic indicators to predict life expectancy '
                'using state-of-the-art ML models.'
            ).classes('text-gray-700')

        create_input_form(selected_model)
        create_results_section()

        with ui.card().classes('w-full mt-8 p-4 bg-gray-100'):
            ui.label('ℹ️ About').classes('font-bold mb-2')
            ui.label('This system uses XGBoost, LightGBM, and CatBoost models trained on a life expectancy dataset covering 179 countries from 2000 to 2015.')
            ui.label('Models achieve strong performance with comprehensive validation.')
            ui.label('© 2025 Group 13 Project - Life Expectancy Prediction System')


# ============================================================================
# Run Application
# ============================================================================

if __name__ in {'__main__', '__mp_main__'}:
    ui.run(
        title='Life Expectancy Predictor',
        host='0.0.0.0',
        port=8080,
        reload=False,
        show=True,
    )
