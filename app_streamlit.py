import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Fraud Detection Demo",
    page_icon="💳",
    layout="wide",
)

# ===================== Загрузка модели =====================
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load("artifacts/fraud_RandomForest.joblib")

    data = np.load("artifacts/scaler_params.npz", allow_pickle=True)
    scaler = StandardScaler()
    scaler.mean_ = data["mean_"]
    scaler.scale_ = data["scale_"]
    feature_cols = list(data["cols"])
    return model, scaler, feature_cols

model, scaler, feature_cols = load_model_and_scaler()

# ===================== Сайдбар =====================
with st.sidebar:
    st.header("⚙️ Настройки")

    uploaded_file = st.file_uploader(
    "Загрузить файл (CSV или Excel)",
    type=["csv", "xlsx", "xls"]
)

    st.markdown("**Порог отнесения к fraud**")
    threshold = st.slider(
        "Чем выше порог — тем меньше, но более уверенные fraud-срабатывания",
        min_value=0.0,
        max_value=1.0,
        value=0.55,
        step=0.01,
        label_visibility="collapsed",
    )

st.title("💳 Детекция мошенничества по транзакциям")
st.write("Загрузите CSV с теми же признаками, что использовались при обучении модели.")

# ===================== Основной блок =====================
if uploaded_file is not None:
    file_name = uploaded_file.name.lower()

    # Определяем, как читать файл
    try:
        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif file_name.endswith(".xlsx") or file_name.endswith(".xls"):
            # для Excel нужен пакет openpyxl
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        else:
            st.error("Поддерживаются только файлы CSV, XLSX или XLS.")
            st.stop()
    except Exception as e:
        st.error(f"Не удалось прочитать файл: {e}")
        st.stop()

    st.write("Размер загруженного датасета:", df.shape)

    # 1. Если нет Hour, но есть Time – досчитаем Hour так же, как в ноутбуке
    if "Hour" not in df.columns and "Time" in df.columns:
        df["Hour"] = (df["Time"] // 3600).astype(int)

    # 2. Проверяем признаки
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        st.error(
            f"В загруженном файле не хватает столбцов: {missing}. "
            f"Ожидаются признаки: {feature_cols}"
        )
    else:
        # 3. Прогон через модель
        X = df[feature_cols].copy()

        # Проверяем типы
        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            st.error(
                "Следующие признаки не являются числовыми и не могут быть поданы в модель: "
                f"{non_numeric}. "
                "В Excel эти столбцы должны быть числами (как в обучающем датасете)."
            )
            st.stop()

        X_scaled = scaler.transform(X.to_numpy())

        proba = model.predict_proba(X_scaled)[:, 1]
        pred = (proba >= threshold).astype(int)

        df_result = df.copy()
        df_result["fraud_score"] = proba
        df_result["fraud_pred"] = pred

        # ===================== Верхние метрики =====================
        total_tx = len(df_result)
        fraud_count = int((df_result["fraud_pred"] == 1).sum())
        fraud_share = fraud_count / total_tx * 100 if total_tx > 0 else 0.0

        col1, col2, col3 = st.columns(3)
        col1.metric("Всего транзакций", f"{total_tx:,}".replace(",", " "))
        col2.metric("Fraud-транзакций", f"{fraud_count:,}".replace(",", " "))
        col3.metric("Доля fraud", f"{fraud_share:.3f} %")

        # ===================== Вкладки =====================
        tab_overview, tab_all, tab_fraud = st.tabs(
            ["📊 Обзор", "📋 Все транзакции", "🚨 Только fraud"]
        )

        # --- Обзор ---
        with tab_overview:
            st.subheader("Распределение fraud_score")
            # Сортировка для более аккуратного графика
            df_sorted = df_result.sort_values("fraud_score").reset_index(drop=True)
            st.line_chart(df_sorted["fraud_score"])

            st.markdown("**Пример первых строк (все транзакции):**")
            st.dataframe(
                df_result.head(20).style.format({"fraud_score": "{:.3f}"})
            )

        # --- Все транзакции ---
        with tab_all:
            st.subheader("Все транзакции с оценкой fraud_score")
            n_rows_all = st.number_input(
                "Сколько строк показать",
                min_value=10,
                max_value=min(1000, total_tx),
                value=min(100, total_tx),
                step=10,
            )
            st.dataframe(
                df_result.head(int(n_rows_all)).style.format({"fraud_score": "{:.3f}"})
            )

        # --- Только fraud ---
        df_fraud = df_result[df_result["fraud_pred"] == 1].copy()

        with tab_fraud:
            st.subheader("Только fraud-транзакции")
            if fraud_count == 0:
                st.info("При текущем пороге fraud-транзакций не найдено.")
            else:
                n_rows_fraud = st.number_input(
                    "Сколько fraud-строк показать",
                    min_value=10,
                    max_value=min(500, fraud_count),
                    value=min(100, fraud_count),
                    step=10,
                    key="fraud_rows",
                )
                st.dataframe(
                    df_fraud.head(int(n_rows_fraud)).style.format(
                        {"fraud_score": "{:.3f}"}
                    )
                )

        # ===================== Кнопки выгрузки =====================
        st.markdown("---")
        st.subheader("Экспорт результатов")

        col_a, col_b = st.columns(2)

        with col_a:
            st.download_button(
                "⬇️ Скачать все результаты",
                df_result.to_csv(index=False).encode("utf-8"),
                file_name="fraud_scored_streamlit.csv",
                mime="text/csv",
            )

        with col_b:
            st.download_button(
                "⬇️ Скачать только fraud-транзакции",
                df_fraud.to_csv(index=False).encode("utf-8"),
                file_name="fraud_only_streamlit.csv",
                mime="text/csv",
                disabled=(fraud_count == 0),
            )

else:
    st.info("Сначала загрузите файл через меню слева.")
