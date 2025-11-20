import streamlit as st
import pandas as pd
import joblib, json, os

st.set_page_config(page_title='Employee Attrition Prediction', layout='centered')
st.title('🎯 Employee Attrition Prediction App')

MODEL_FILE = 'random_forest_model.pkl'
FEATURE_FILE = 'feature_columns1.json'

# Load model
model, feature_cols = None, None
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found')

# Load feature list
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, 'r') as f:
        feature_cols = json.load(f)
else:
    st.error('❌ Feature list not found')

st.header('Enter Employee Information:')

# Create three columns for better layout
col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input('Age', min_value=18, max_value=65, value=30)
    daily_rate = st.number_input('Daily Rate', min_value=100, max_value=2000, value=800)
    distance_from_home = st.number_input('Distance From Home', min_value=1, max_value=30, value=5)
    education = st.selectbox('Education', [1, 2, 3, 4, 5], format_func=lambda x: {1:'Below College', 2:'College', 3:'Bachelor', 4:'Master', 5:'Doctor'}[x])
    environment_satisfaction = st.slider('Environment Satisfaction', 1, 4, 3)
    gender = st.selectbox('Gender', [0, 1], format_func=lambda x: 'Female' if x==0 else 'Male')
    hourly_rate = st.number_input('Hourly Rate', min_value=30, max_value=100, value=65)
    job_involvement = st.slider('Job Involvement', 1, 4, 3)

with col2:
    job_level = st.selectbox('Job Level', [1, 2, 3, 4, 5])
    job_satisfaction = st.slider('Job Satisfaction', 1, 4, 3)
    monthly_income = st.number_input('Monthly Income', min_value=1000, max_value=30000, value=5000)
    monthly_rate = st.number_input('Monthly Rate', min_value=2000, max_value=27000, value=14000)
    num_companies_worked = st.number_input('Companies Worked', min_value=0, max_value=10, value=2)
    overtime = st.selectbox('OverTime', [0, 1], format_func=lambda x: 'No' if x==0 else 'Yes')
    percent_salary_hike = st.slider('Salary Hike %', 11, 25, 15)
    performance_rating = st.selectbox('Performance Rating', [3, 4])

with col3:
    relationship_satisfaction = st.slider('Relationship Satisfaction', 1, 4, 3)
    stock_option_level = st.selectbox('Stock Option Level', [0, 1, 2, 3])
    total_working_years = st.number_input('Total Working Years', min_value=0, max_value=40, value=10)
    training_times_last_year = st.number_input('Training Times Last Year', min_value=0, max_value=6, value=2)
    work_life_balance = st.slider('Work Life Balance', 1, 4, 3)
    years_at_company = st.number_input('Years At Company', min_value=0, max_value=40, value=5)
    years_in_current_role = st.number_input('Years In Current Role', min_value=0, max_value=20, value=3)
    years_since_last_promotion = st.number_input('Years Since Last Promotion', min_value=0, max_value=15, value=1)
    years_with_curr_manager = st.number_input('Years With Curr Manager', min_value=0, max_value=20, value=3)

# Categorical features
st.subheader('Categorical Information')
col_cat1, col_cat2 = st.columns(2)
with col_cat1:
    business_travel = st.selectbox('Business Travel', ['Non-Travel', 'Travel_Rarely', 'Travel_Frequently'])
    department = st.selectbox('Department', ['Human Resources', 'Research & Development', 'Sales'])
    education_field = st.selectbox('Education Field', ['Human Resources', 'Life Sciences', 'Marketing', 'Medical', 'Other', 'Technical Degree'])
with col_cat2:
    job_role = st.selectbox('Job Role', ['Healthcare Representative', 'Human Resources', 'Laboratory Technician', 'Manager', 'Manufacturing Director', 'Research Director', 'Research Scientist', 'Sales Executive', 'Sales Representative'])
    marital_status = st.selectbox('Marital Status', ['Divorced', 'Married', 'Single'])

if st.button('🔮 Predict Attrition', type='primary'):
    if model is None or feature_cols is None:
        st.error('❌ Model or feature list not loaded.')
    else:
        # Create input with EXACT column names as used in training
        input_data = {
            'Age': age,
            'DailyRate': daily_rate,
            'DistanceFromHome': distance_from_home,
            'Education': education,
            'EnvironmentSatisfaction': environment_satisfaction,
            'Gender': gender,
            'HourlyRate': hourly_rate,
            'JobInvolvement': job_involvement,
            'JobLevel': job_level,
            'JobSatisfaction': job_satisfaction,
            'MonthlyIncome': monthly_income,
            'MonthlyRate': monthly_rate,
            'NumCompaniesWorked': num_companies_worked,
            'OverTime': overtime,
            'PercentSalaryHike': percent_salary_hike,
            'PerformanceRating': performance_rating,
            'RelationshipSatisfaction': relationship_satisfaction,
            'StockOptionLevel': stock_option_level,
            'TotalWorkingYears': total_working_years,
            'TrainingTimesLastYear': training_times_last_year,
            'WorkLifeBalance': work_life_balance,
            'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': years_in_current_role,
            'YearsSinceLastPromotion': years_since_last_promotion,
            'YearsWithCurrManager': years_with_curr_manager,
            # One-hot encoded categorical features
            'BusinessTravel_Travel_Frequently': 1 if business_travel == 'Travel_Frequently' else 0,
            'BusinessTravel_Travel_Rarely': 1 if business_travel == 'Travel_Rarely' else 0,
            'Department_Research & Development': 1 if department == 'Research & Development' else 0,
            'Department_Sales': 1 if department == 'Sales' else 0,
            'EducationField_Life Sciences': 1 if education_field == 'Life Sciences' else 0,
            'EducationField_Marketing': 1 if education_field == 'Marketing' else 0,
            'EducationField_Medical': 1 if education_field == 'Medical' else 0,
            'EducationField_Other': 1 if education_field == 'Other' else 0,
            'EducationField_Technical Degree': 1 if education_field == 'Technical Degree' else 0,
            'JobRole_Human Resources': 1 if job_role == 'Human Resources' else 0,
            'JobRole_Laboratory Technician': 1 if job_role == 'Laboratory Technician' else 0,
            'JobRole_Manager': 1 if job_role == 'Manager' else 0,
            'JobRole_Manufacturing Director': 1 if job_role == 'Manufacturing Director' else 0,
            'JobRole_Research Director': 1 if job_role == 'Research Director' else 0,
            'JobRole_Research Scientist': 1 if job_role == 'Research Scientist' else 0,
            'JobRole_Sales Executive': 1 if job_role == 'Sales Executive' else 0,
            'JobRole_Sales Representative': 1 if job_role == 'Sales Representative' else 0,
            'MaritalStatus_Married': 1 if marital_status == 'Married' else 0,
            'MaritalStatus_Single': 1 if marital_status == 'Single' else 0
        }

        # Create DataFrame and ensure column order matches training
        input_df = pd.DataFrame([input_data])
        input_df = input_df[feature_cols]  # Reorder to match model's expected feature order

        # Make prediction
        pred = model.predict(input_df)[0]
        pred_proba = model.predict_proba(input_df)[0]

        # Display result with styling
        if pred == 1:
            st.error(f'⚠️ **HIGH RISK**: Employee will likely LEAVE')
            st.metric("Attrition Probability", f"{pred_proba[1]:.1%}")
        else:
            st.success(f'✅ **LOW RISK**: Employee will likely STAY')
            st.metric("Retention Probability", f"{pred_proba[0]:.1%}")

        # Show input summary
        st.subheader('Input Summary')
        with st.expander('View All Input Features'):
            st.dataframe(input_df.T, use_container_width=True)
