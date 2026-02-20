import streamlit as st
import pandas as pd
import numpy as np
import pickle
from hijri_converter import Gregorian  # المكتبة اللي بتحول لميلادي وهجري

# 1. تحميل الملفات (الأساسيات)
@st.cache_resource
def load_assets():
    model = pickle.load(open("model.pkl", "rb"))
    ohe = pickle.load(open("one_hot_encoder.pkl", "rb"))
    te = pickle.load(open("target_encoder.pkl", "rb"))
    pt = pickle.load(open("scaling_yeo.pkl", "rb"))
    return model, ohe, te, pt

model, ohe, te, pt = load_assets()

# دالة ذكية لتحديد رمضان وشعبان أوتوماتيكياً
def get_islamic_period(date_obj):
    try:
        # تحويل التاريخ المختار لهجري
        hijri = Gregorian(date_obj.year, date_obj.month, date_obj.day).to_hijri()
        if hijri.month == 9:
            return 'Ramadan'
        elif hijri.month == 8:
            return 'Shaban'
        else:
            return 'Other'
    except:
        return 'Other'

# القوائم
commodities = [
    'Pasta', 'Potatoes', 'Rice', 'Wheat flour', 'Sugar', 
    'Ghee (artificial)', 'Ghee (natural)', 'Beans (fava, dry)', 
    'Garlic', 'Onions (red)', 'Onions (white)', 'Tomatoes', 
    'Meat (beef)', 'Lentils', 'Meat (chicken, frozen)', 'Oil (maize)', 
    'Eggs', 'Oil (sunflower)', 'Milk', 'Oil (mixed)', 'Fish (tilapia)', 
    'Cheese (picon)', 'Meat (beef, without bones)', 'Cheese', 
    'Wheat flour (unpacked, 72%)', 'Eggs (medium size)', 
    'Cheese (local, processed, Nesto)', 'Milk (fresh)', 'Oil (cotton)', 
    'Cucumbers (medium sized)', 'Meat (chicken, farm)'
]
categories = [
    'cereals and tubers', 
    'miscellaneous food', 
    'oil and fats', 
    'pulses and nuts', 
    'vegetables and fruits', 
    'meat, fish and eggs', 
    'milk and dairy'
]
units = ['KG', 'L', 'Unit']

st.title("💰 برنامج توقع الأسعار الذكي")

# المدخلات
with st.form("my_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        s_commodity = st.selectbox("اختار السلعة", commodities)
        s_category = st.selectbox("الفئة", categories)
        s_unit = st.selectbox("الوحدة", units)
        
    with col2:
        s_date = st.date_input("اختار التاريخ")
        # هنا بنعرف الـ Period لوحدنا
        current_period = get_islamic_period(s_date)
        st.write(f"المناسبة المكتشفة: **{current_period}**")
        
    submit = st.form_submit_button("احسب السعر المتوقع")

if submit:
    # 1. تجهيز الداتا
    df_input = pd.DataFrame({
        'commodity': [s_commodity],
        'unit': [s_unit],
        'category': [s_category],
        'Period': [current_period], # بنستخدم اللي طلع من الدالة
        'day': [s_date.day],
        'month': [s_date.month],
        'year': [s_date.year]
    })

    # 2. التحويل (Encoding)
    df_input['commodity'] = te.transform(df_input[['commodity']])
    
    ohe_cols = ['unit', 'category', 'Period']
    encoded = ohe.transform(df_input[ohe_cols])
    df_encoded = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(ohe_cols))

    # 3. الدمج
    final_df = pd.concat([df_input.drop(ohe_cols, axis=1), df_encoded], axis=1)

    # 4. الترتيب الإجباري (نفس ترتيب x_train بالظبط)
    correct_order = [
        'commodity', 'day', 'month', 'year', 
        'unit_KG', 'unit_L', 'unit_Unit', 
        'category_meat, fish and eggs', 'category_milk and dairy', 
        'category_miscellaneous food', 'category_oil and fats', 
        'category_pulses and nuts', 'category_vegetables and fruits', 
        'Period_Ramadan', 'Period_Shaban'
    ]
    
    for col in correct_order:
        if col not in final_df.columns:
            final_df[col] = 0
            
    final_df = final_df[correct_order]

    # 5. التوقع وفك التشفير
    try:
        pred = model.predict(final_df)
        # مهم جداً: الـ inverse_transform بيرجع السعر لأصله
        price = pt.inverse_transform(pred.reshape(-1, 1))
        
        st.success(f"السعر المتوقع لـ {s_commodity} هو: {price[0][0]:.2f} جنيه")
    except Exception as e:
        st.error(f"حدث خطأ أثناء الحساب: {e}")