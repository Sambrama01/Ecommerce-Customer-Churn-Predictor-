import numpy as np
import pandas as pd
import shap


def _to_native(value):
    """Convert NumPy/Pandas values into MongoDB-friendly Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


def _get_positive_class_shap_values(classifier, transformed_input):
    """Return SHAP values for the churn class (class label 1)."""

    explainer = shap.TreeExplainer(classifier)

    try:
        raw_values = explainer.shap_values(
            transformed_input,
            check_additivity=False
        )
    except TypeError:
        raw_values = explainer.shap_values(transformed_input)

    classes = list(classifier.classes_)
    churn_index = classes.index(1)

    if isinstance(raw_values, list):
        values = np.asarray(raw_values[churn_index])

    else:
        values = np.asarray(raw_values)

        if values.ndim == 3:
            # Common SHAP formats:
            # (samples, features, classes)
            # (classes, samples, features)
            if values.shape[-1] == len(classes):
                values = values[:, :, churn_index]
            elif values.shape[0] == len(classes):
                values = values[churn_index]

        elif values.ndim != 2:
            raise ValueError(
                f"Unsupported SHAP output shape: {values.shape}"
            )

    if values.ndim == 2:
        values = values[0]

    return values, explainer


def _get_original_feature(transformed_name, original_features):
    """Identify the original column behind an encoded feature."""

    clean_name = transformed_name.split("__", 1)[-1]

    # Longest match first avoids ambiguity with column names
    # that share a common prefix.
    for feature in sorted(original_features, key=len, reverse=True):
        if (
            clean_name == feature
            or clean_name.startswith(feature + "_")
        ):
            return feature

    return clean_name


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def generate_customer_recommendations(
    model,
    customer_data,
    risk_level
):
    """
    Generate individual SHAP explanations and retention actions.

    SHAP values indicate how features contribute to the model's
    prediction. They do not establish real-world causation.
    """

    if risk_level not in ["Medium", "High"]:
        return [], []

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_columns = list(model.feature_names_in_)

    input_data = pd.DataFrame([
        {
            feature: customer_data[feature]
            for feature in feature_columns
        }
    ])

    transformed_input = preprocessor.transform(input_data)

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    feature_names = list(preprocessor.get_feature_names_out())

    shap_values, _ = _get_positive_class_shap_values(
        classifier,
        transformed_input
    )

    if len(shap_values) != len(feature_names):
        raise ValueError(
            "SHAP values do not match the transformed feature columns."
        )

    # Combine one-hot encoded feature contributions into
    # their original customer-data columns.
    aggregated = {}

    for transformed_name, shap_value in zip(
        feature_names,
        shap_values
    ):
        original_feature = _get_original_feature(
            transformed_name,
            feature_columns
        )

        aggregated[original_feature] = (
            aggregated.get(original_feature, 0.0)
            + float(shap_value)
        )

    positive_factors = [
        (feature, contribution)
        for feature, contribution in aggregated.items()
        if contribution > 0
    ]

    positive_factors.sort(
        key=lambda item: item[1],
        reverse=True
    )

    contributing_factors = []

    for feature, contribution in positive_factors[:5]:
        contributing_factors.append({
            "feature": feature,
            "value": _to_native(customer_data.get(feature)),
            "shap_value": round(contribution, 6),
            "direction": "Increases predicted churn"
        })

    recommendations = []

    def add_recommendation(
        feature,
        title,
        reason,
        action
    ):
        recommendations.append({
            "factor": feature,
            "title": title,
            "reason": reason,
            "action": action,
            "priority": (
                "High" if risk_level == "High" else "Medium"
            )
        })

    # Generate an action only when the feature has a positive
    # SHAP contribution AND the customer's value supports it.
    for feature, contribution in positive_factors:

        value = customer_data.get(feature)
        numeric_value = _number(value)

        if feature == "Complain" and numeric_value == 1:
            add_recommendation(
                feature,
                "Resolve Customer Complaint",
                "The customer has reported a complaint, and this feature "
                "is contributing positively to the churn prediction.",
                "Contact the customer, understand the unresolved issue, "
                "and arrange a prompt resolution."
            )

        elif (
            feature == "SatisfactionScore"
            and numeric_value is not None
            and numeric_value <= 2
        ):
            add_recommendation(
                feature,
                "Improve Customer Satisfaction",
                "The customer's satisfaction score is low and is "
                "contributing positively to the churn prediction.",
                "Follow up with the customer, collect feedback, and "
                "address the problems affecting their experience."
            )

        elif (
            feature == "OrderCount"
            and numeric_value is not None
            and numeric_value <= 2
        ):
            add_recommendation(
                feature,
                "Encourage Repeat Purchases",
                "The customer has a low order count, and this feature "
                "is contributing positively to the churn prediction.",
                "Offer relevant product suggestions, loyalty points, "
                "or a suitable repeat-purchase incentive."
            )

        elif (
            feature == "DaySinceLastOrder"
            and numeric_value is not None
            and numeric_value >= 15
        ):
            add_recommendation(
                feature,
                "Re-engage Inactive Customer",
                "The customer has not ordered recently, and this feature "
                "is contributing positively to the churn prediction.",
                "Send a personalised reminder and relevant product "
                "recommendations to encourage another purchase."
            )

        elif (
            feature == "Tenure"
            and numeric_value is not None
            and numeric_value <= 6
        ):
            add_recommendation(
                feature,
                "Strengthen New-Customer Engagement",
                "The customer's tenure is relatively short and is "
                "contributing positively to the churn prediction.",
                "Provide onboarding guidance, introduce loyalty benefits, "
                "and follow up on the customer's initial experience."
            )

        elif (
            feature == "HourSpendOnApp"
            and numeric_value is not None
            and numeric_value <= 1
        ):
            add_recommendation(
                feature,
                "Improve App Engagement",
                "The customer spends very little time on the app, and "
                "this feature is contributing positively to the churn "
                "prediction.",
                "Improve product discovery with personalised suggestions "
                "and send relevant app-engagement notifications."
            )

        elif (
            feature == "WarehouseToHome"
            and numeric_value is not None
            and numeric_value >= 20
        ):
            add_recommendation(
                feature,
                "Improve Delivery Experience",
                "The customer's delivery distance is relatively high "
                "and this feature is contributing positively to the "
                "churn prediction.",
                "Review delivery timelines, provide accurate tracking "
                "updates, and explore faster or more convenient delivery "
                "options."
            )

        elif (
            feature == "CouponUsed"
            and numeric_value is not None
            and numeric_value <= 1
        ):
            add_recommendation(
                feature,
                "Introduce Personalised Offers",
                "The customer has used very few coupons and this feature "
                "is contributing positively to the churn prediction.",
                "Provide a relevant personalised discount or limited-time "
                "offer to encourage another purchase."
            )

        elif (
            feature == "NumberOfDeviceRegistered"
            and numeric_value is not None
            and numeric_value <= 1
        ):
            add_recommendation(
                feature,
                "Improve Customer Engagement",
                "The customer has very few registered devices and this "
                "feature is contributing positively to the churn prediction.",
                "Make account access easier and introduce personalised "
                "shopping features to encourage regular engagement."
            )

        elif (
            feature == "PreferredPaymentMode"
            and value is not None
        ):
            add_recommendation(
                feature,
                "Review Payment Experience",
                "The customer's preferred payment mode is contributing "
                "positively to the churn prediction.",
                "Review the customer's payment experience and offer "
                "convenient, reliable payment options."
            )

    # If SHAP identifies positive signals but none match the
    # available action rules, show a transparent review action.
    if not recommendations and positive_factors:
        top_feature, top_contribution = positive_factors[0]

        recommendations.append({
            "factor": top_feature,
            "title": "Review Customer-Specific Risk Signal",
            "reason": (
                f"{top_feature} is one of the strongest features "
                "pushing this customer's prediction towards churn."
            ),
            "action": (
                "Review this customer's behaviour and contact history "
                "before choosing an appropriate retention action."
            ),
            "priority": (
                "High" if risk_level == "High" else "Medium"
            )
        })

    return contributing_factors, recommendations