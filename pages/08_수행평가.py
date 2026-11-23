
import streamlit as st
import pandas as pd
import numpy as np
import re
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor


# ==========================================
# 1. 페이지 설정
# ==========================================

st.set_page_config(
    page_title="AI 초콜릿 추천",
    page_icon="🍬",
    layout="centered"
)

# 기존 프로젝트의 다른 페이지 메뉴 숨기기
st.markdown("""
<style>
[data-testid="stSidebar"] {
    display: none;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

.stApp {
    background-color: #FFF9F2;
}

h1, h2, h3 {
    color: #75452E;
}

.stButton > button {
    background-color: #75452E;
    color: white;
    border-radius: 12px;
    height: 52px;
    font-size: 17px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #A66A45;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #F5E8DB;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 사이트 제목
# ==========================================

st.title("🍬 AI 초콜릿 추천")

st.write(
    "나의 초콜릿 취향을 선택하면 "
    "인공지능이 취향에 맞는 초콜릿 TOP 5를 추천합니다."
)

st.divider()


# ==========================================
# 3. 데이터 불러오기
# ==========================================

@st.cache_data
def load_data():

    # 현재 Python 파일은 pages 폴더에 있음
    current_folder = Path(__file__).resolve().parent

    # CSV 파일은 pages 폴더의 상위 폴더에 있음
    parent_folder = current_folder.parent

    # CSV 파일 찾기
    possible_files = [
        parent_folder / "flavors_of_cacao.csv",
        parent_folder / "flavors_of_cacao.csv",
        parent_folder / "flavors_of_cacao.csv"
    ]

    # 이름이 다른 경우에도 자동 검색
    possible_files += list(
        parent_folder.glob("flavors_of_cacao*.csv")
    )

    csv_path = next(
        (file for file in possible_files if file.exists()),
        None
    )

    if csv_path is None:
        raise FileNotFoundError(
            "CSV 파일을 찾을 수 없습니다. "
            "상위 폴더에 flavors_of_cacao CSV 파일을 넣어 주세요."
        )

    # 데이터 읽기
    data = pd.read_csv(csv_path)

    # 열 이름 정리 함수
    def normalize_column(name):

        return re.sub(
            r"[^a-z0-9]",
            "",
            str(name).lower()
        )

    # 실제 CSV 열 이름과 사용할 열 이름 연결
    column_mapping = {
        "companymakerifknown": "Company",
        "specificbeanoriginorbarname": "Bean_Origin",
        "ref": "REF",
        "reviewdate": "Review_Date",
        "cocoapercent": "Cocoa_Percent",
        "companylocation": "Company_Location",
        "rating": "Rating",
        "beantype": "Bean_Type",
        "broadbeanorigin": "Broad_Origin"
    }

    rename_dict = {}

    for col in data.columns:

        normalized = normalize_column(col)

        if normalized in column_mapping:

            rename_dict[col] = column_mapping[normalized]

    data = data.rename(columns=rename_dict)

    # 필수 열이 없으면 생성
    required_columns = [
        "Company",
        "Bean_Origin",
        "Review_Date",
        "Cocoa_Percent",
        "Rating",
        "Bean_Type",
        "Broad_Origin"
    ]

    for col in required_columns:

        if col not in data.columns:
            data[col] = np.nan

    # 카카오 함량 숫자로 변환
    data["Cocoa_Percent"] = pd.to_numeric(
        data["Cocoa_Percent"]
        .astype(str)
        .str.replace("%", "", regex=False),
        errors="coerce"
    )

    # 평점 숫자로 변환
    data["Rating"] = pd.to_numeric(
        data["Rating"],
        errors="coerce"
    )

    # 평가 연도 숫자로 변환
    data["Review_Date"] = pd.to_numeric(
        data["Review_Date"],
        errors="coerce"
    )

    # 평점과 카카오 함량이 없는 행 제거
    data = data.dropna(
        subset=["Cocoa_Percent", "Rating"]
    )

    # 비정상적인 값 제거
    data = data[
        data["Cocoa_Percent"].between(0, 100) &
        data["Rating"].between(0, 5)
    ].copy()

    # 문자 데이터 전처리
    text_columns = [
        "Company",
        "Bean_Origin",
        "Bean_Type",
        "Broad_Origin"
    ]

    for col in text_columns:

        data[col] = (
            data[col]
            .astype("string")
            .str.strip()
        )

        data[col] = data[col].replace(
            ["", "nan", "None", "<NA>"],
            pd.NA
        )

        data[col] = data[col].fillna("정보 없음")

    return data


try:

    df = load_data()

except Exception as e:

    st.error(f"데이터 불러오기 오류: {e}")
    st.stop()


# 데이터 개수 확인
if len(df) < 10:

    st.error("인공지능 학습에 필요한 데이터가 부족합니다.")
    st.stop()


# ==========================================
# 4. 인공지능 모델 학습
# ==========================================

categorical_columns = [
    "Company",
    "Bean_Origin",
    "Bean_Type",
    "Broad_Origin"
]

numeric_columns = [
    "Cocoa_Percent",
    "Review_Date"
]

feature_columns = (
    categorical_columns + numeric_columns
)


@st.cache_resource
def train_ai(data):

    X = data[feature_columns].copy()
    y = data["Rating"].copy()

    # 범주형 데이터 처리
    categorical_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # 숫자형 데이터 처리
    numeric_transformer = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    # 전처리
    preprocessor = ColumnTransformer([
        (
            "categorical",
            categorical_transformer,
            categorical_columns
        ),
        (
            "numeric",
            numeric_transformer,
            numeric_columns
        )
    ])

    # 랜덤 포레스트 회귀 모델
    model = Pipeline([
        ("preprocessor", preprocessor),

        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                min_samples_leaf=2,
                n_jobs=-1
            )
        )
    ])

    # 인공지능 학습
    model.fit(X, y)

    return model


with st.spinner("🤖 인공지능이 초콜릿 데이터를 학습하고 있어요..."):

    model = train_ai(df)


# ==========================================
# 5. 사용자 취향 입력
# ==========================================

st.subheader("💝 나의 초콜릿 취향")

st.write(
    "아래 항목에서 원하는 초콜릿의 특징을 선택해 주세요."
)

col1, col2 = st.columns(2)

with col1:

    cocoa = st.slider(
        "🍫 원하는 카카오 함량",
        min_value=40,
        max_value=100,
        value=70,
        step=1
    )

    st.caption(
        f"선택한 카카오 함량: {cocoa}%"
    )


with col2:

    origin_list = sorted(
        df["Broad_Origin"].unique().tolist()
    )

    origin = st.selectbox(
        "🌎 선호하는 카카오 원산지",
        ["상관없음"] + origin_list
    )


bean_list = sorted(
    df["Bean_Type"].unique().tolist()
)

bean = st.selectbox(
    "🌱 선호하는 카카오 원두 종류",
    ["상관없음"] + bean_list
)


st.divider()


# ==========================================
# 6. AI 초콜릿 추천 함수
# ==========================================

def recommend_chocolate(
    data,
    cocoa_preference,
    origin_preference,
    bean_preference
):

    candidates = data.copy()

    # 원산지 조건 적용
    if origin_preference != "상관없음":

        candidates = candidates[
            candidates["Broad_Origin"] == origin_preference
        ].copy()

    # 원두 종류 조건 적용
    if bean_preference != "상관없음":

        candidates = candidates[
            candidates["Bean_Type"] == bean_preference
        ].copy()

    # 회사별 제품 개수 확인
    def company_count(frame):

        return frame[
            frame["Company"] != "정보 없음"
        ]["Company"].nunique()

    # 서로 다른 회사 5개가 부족하면 원두 조건 완화
    if company_count(candidates) < 5:

        candidates = data.copy()

        if origin_preference != "상관없음":

            candidates = candidates[
                candidates["Broad_Origin"] == origin_preference
            ].copy()

    # 그래도 부족하면 전체 데이터 사용
    if company_count(candidates) < 5:

        candidates = data.copy()

    # 회사 정보가 없는 제품은 추천에서 제외
    candidates = candidates[
        candidates["Company"] != "정보 없음"
    ].copy()

    # AI 예상 평점 계산
    candidates["AI_예상평점"] = model.predict(
        candidates[feature_columns]
    )

    # 예상 평점은 0~5 범위로 제한
    candidates["AI_예상평점"] = np.clip(
        candidates["AI_예상평점"],
        0,
        5
    )

    # 사용자가 원하는 카카오 함량과의 차이
    candidates["함량차이"] = abs(
        candidates["Cocoa_Percent"] -
        cocoa_preference
    )

    # 추천 점수 계산
    # 예상 평점이 높고 원하는 카카오 함량에 가까울수록 유리
    candidates["추천점수"] = (
        candidates["AI_예상평점"]
        - candidates["함량차이"] * 0.025
    )

    # 추천 점수가 높은 순서대로 정렬
    candidates = candidates.sort_values(
        by="추천점수",
        ascending=False
    )

    # 같은 회사 중복 제거
    # 한 회사당 가장 높은 추천 점수를 받은 제품만 남김
    result = candidates.drop_duplicates(
        subset=["Company"],
        keep="first"
    ).head(5).copy()

    result = result.reset_index(drop=True)

    return result


# ==========================================
# 7. 추천 버튼
# ==========================================

if st.button(
    "🍬 AI 초콜릿 추천받기",
    use_container_width=True
):

    result = recommend_chocolate(
        df,
        cocoa,
        origin,
        bean
    )

    if len(result) == 0:

        st.error(
            "추천할 수 있는 초콜릿 데이터가 없습니다."
        )

    else:

        st.balloons()

        st.success(
            "나에게 맞는 초콜릿 추천이 완료되었습니다!"
        )

        st.header("🏆 나만의 초콜릿 TOP 5")

        if len(result) < 5:

            st.warning(
                "조건에 맞는 서로 다른 제조 회사가 "
                "5개보다 적어 일부 순위만 표시합니다."
            )

        # ==================================
        # 추천 결과 표시
        # ==================================

        for i, row in result.iterrows():

            rank = i + 1

            with st.container(border=True):

                st.subheader(
                    f"{rank}위 🏅 {row['Company']}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        f"🍫 카카오 함량: "
                        f"{row['Cocoa_Percent']}%"
                    )

                    st.write(
                        f"🌎 카카오 원산지: "
                        f"{row['Broad_Origin']}"
                    )

                with col2:

                    st.write(
                        f"🌱 원두 종류: "
                        f"{row['Bean_Type']}"
                    )

                    st.write(
                        f"⭐ AI 예상 평점: "
                        f"{row['AI_예상평점']:.2f}점"
                    )

                st.caption(
                    f"제품명: {row['Bean_Origin']}"
                )

        # ==================================
        # 추천 결과 표
        # ==================================

        st.divider()

        st.subheader("📋 추천 결과 한눈에 보기")

        display_data = result[
            [
                "Company",
                "Bean_Origin",
                "Cocoa_Percent",
                "Broad_Origin",
                "AI_예상평점"
            ]
        ].copy()

        display_data.insert(
            0,
            "순위",
            range(1, len(display_data) + 1)
        )

        display_data.columns = [
            "순위",
            "제조 회사",
            "초콜릿 제품",
            "카카오 함량(%)",
            "원산지",
            "AI 예상 평점"
        ]

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        # ==================================
        # 추천 평점 그래프
        # ==================================

        st.divider()

        st.subheader("📊 AI 추천 초콜릿 평점 비교")

        chart_data = result[
            ["AI_예상평점"]
        ].copy()

        chart_data.index = [
            f"{i}위 {company}"
            for i, company in enumerate(
                result["Company"],
                start=1
            )
        ]

        chart_data.columns = ["AI 예상 평점"]

        st.bar_chart(
            chart_data,
            y="AI 예상 평점"
        )

        # ==================================
        # 추천 알고리즘 설명
        # ==================================

        st.divider()

        st.subheader("🤖 AI 추천 원리")

        st.write("""
        ① 기존 초콜릿 데이터를 인공지능에 학습시킵니다.

        ② 사용자가 카카오 함량, 원산지, 원두 종류를 선택합니다.

        ③ 랜덤 포레스트 알고리즘이 각 초콜릿의 예상 평점을 계산합니다.

        ④ 사용자가 원하는 카카오 함량과의 차이를 반영합니다.

        ⑤ 같은 제조 회사의 중복을 제거하고 서로 다른 회사의
        초콜릿 TOP 5를 추천합니다.
        """)

        st.info(
            "추천 결과는 과거 데이터에 기반한 인공지능의 "
            "예측이며 실제 소비자 만족도를 보장하지 않습니다."
        )


# ==========================================
# 8. 사이트 하단
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#75452E;">
        <h3>🍬 AI 초콜릿 추천</h3>
        <p>인공지능으로 나에게 맞는 초콜릿을 찾아보세요!</p>
    </div>
    """,
    unsafe_allow_html=True
)
