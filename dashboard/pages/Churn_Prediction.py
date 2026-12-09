
import streamlit as st
import pandas as pd
from components import page_header, api_post, load_dataset

df = load_dataset()

page_header(
    "AI Churn Prediction",
    "Evaluate an individual customer using your trained Random Forest model."
)

st.info(
    "Enter customer information below. The model will calculate "
    "the churn probability and save the customer and prediction in MongoDB."
)

if df is None:
    st.error("Historical dataset not found.")
    st.stop()


def get_options(column, fallback):
    if column in df.columns:
        values = df[column].dropna().unique().tolist()
        if values:
            return sorted(values, key=str)
    return fallback


with st.form("churn_prediction_form"):

    st.markdown("### Customer Details")

    c1, c2, c3 = st.columns(3)

    with c1:
        customer_id = st.number_input(
            "Customer ID",
            min_value=1,
            value=100000,
            step=1
        )

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            value=12
        )

        login_device = st.selectbox(
            "Preferred Login Device",
            get_options("PreferredLoginDevice", ["Mobile Phone", "Computer"])
        )

        city_tier = st.selectbox(
            "City Tier",
            get_options("CityTier", [1, 2, 3])
        )

        warehouse = st.number_input(
            "Warehouse to Home Distance",
            min_value=0,
            value=10
        )

        payment_mode = st.selectbox(
            "Preferred Payment Mode",
            get_options(
                "PreferredPaymentMode",
                ["Debit Card", "Credit Card", "E wallet", "Cash on Delivery", "UPI"]
            )
        )

    with c2:
        gender = st.selectbox(
            "Gender",
            get_options("Gender", ["Male", "Female"])
        )

        app_hours = st.number_input(
            "Hours Spent on App",
            min_value=0.0,
            value=3.0,
            step=0.5
        )

        devices = st.number_input(
            "Number of Registered Devices",
            min_value=1,
            value=3
        )

        order_category = st.selectbox(
            "Preferred Order Category",
            get_options(
                "PreferedOrderCat",
                ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"]
            )
        )

        satisfaction = st.selectbox(
            "Satisfaction Score",
            [1, 2, 3, 4, 5]
        )

        marital_status = st.selectbox(
            "Marital Status",
            get_options("MaritalStatus", ["Single", "Married", "Divorced"])
        )

    with c3:
        addresses = st.number_input(
            "Number of Addresses",
            min_value=1,
            value=2
        )

        complain = st.selectbox(
            "Has Customer Complained?",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

        order_hike = st.number_input(
            "Order Amount Hike From Last Year",
            min_value=0.0,
            value=15.0
        )

        coupons = st.number_input(
            "Coupons Used",
            min_value=0,
            value=2
        )

        order_count = st.number_input(
            "Order Count",
            min_value=0,
            value=5
        )

        last_order = st.number_input(
            "Days Since Last Order",
            min_value=0,
            value=3
        )

        cashback = st.number_input(
            "Cashback Amount",
            min_value=0.0,
            value=150.0
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        use_container_width=True
    )


if submitted:

    customer = {
        "CustomerID": int(customer_id),
        "Tenure": int(tenure),
        "PreferredLoginDevice": login_device,
        "CityTier": int(city_tier),
        "WarehouseToHome": int(warehouse),
        "PreferredPaymentMode": payment_mode,
        "Gender": gender,
        "HourSpendOnApp": float(app_hours),
        "NumberOfDeviceRegistered": int(devices),
        "PreferedOrderCat": order_category,
        "SatisfactionScore": int(satisfaction),
        "MaritalStatus": marital_status,
        "NumberOfAddress": int(addresses),
        "Complain": int(complain),
        "OrderAmountHikeFromlastYear": float(order_hike),
        "CouponUsed": int(coupons),
        "OrderCount": int(order_count),
        "DaySinceLastOrder": int(last_order),
        "CashbackAmount": float(cashback)
    }

    with st.spinner("Analysing customer data..."):
        result = api_post("/predictions/", customer)

    if result and result.get("status") == "success":

        st.markdown("---")
        st.markdown("### Prediction Result")

        probability = float(result["churn_percentage"])
        risk = result["risk_level"]
        prediction = int(result["predicted_churn"])

        if prediction == 1:
            st.error("⚠️ This customer is likely to churn.")
        else:
            st.success("✓ This customer is not likely to churn.")

        a, b, c = st.columns(3)

        a.metric("Churn Probability", f"{probability:.2f}%")
        b.metric("Risk Level", risk)
        c.metric("Model Used", result["model_used"])

        st.progress(min(max(probability / 100, 0), 1))

        if risk == "High":
            st.warning("Priority: Consider contacting this customer with a suitable retention offer.")
        elif risk == "Medium":
            st.info("Priority: Monitor this customer and encourage further engagement.")
        else:
            st.success("Priority: Continue regular customer engagement.")

        st.success("Customer and prediction saved successfully in MongoDB.")

        st.caption(f"Prediction ID: {result.get('prediction_id', 'Not provided')}")

    
        st.markdown("---")
        st.markdown("### Customer-Specific SHAP Explanation")

        factors = result.get("contributing_factors", [])

        if factors:
            factor_df = pd.DataFrame(factors)

            st.write(
                "The following features contributed positively "
                "to this customer's churn prediction."
            )

            st.dataframe(
                factor_df,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info(
                "No positive SHAP contributions were returned."
            )

        st.markdown("### Personalised Retention Recommendations")

        recommendations = result.get("recommendations", [])

        if risk == "Low":
            st.success(
                "This customer is classified as Low Risk. "
                "No individual retention recommendations are required."
            )

        elif recommendations:

            for item in recommendations:

                st.markdown(
                    f"#### {item.get('title', 'Retention Action')}"
                )

                st.write(
                    f"**Relevant factor:** {item.get('factor', '')}"
                )

                st.write(
                    f"**Reason:** {item.get('reason', '')}"
                )

                if risk == "High":
                    st.error(
                        f"**Priority action:** {item.get('action', '')}"
                    )
                else:
                    st.info(
                        f"**Preventive action:** {item.get('action', '')}"
                    )

        else:
            st.info(
                "No specific action matched the customer's SHAP "
                "contributions. Review the factors above."
            )
