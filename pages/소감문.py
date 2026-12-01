
import streamlit as st
import streamlit.components.v1 as components
from google import genai
import json

# ---------------------------------
# 1. 기본 페이지 설정
# ---------------------------------
st.set_page_config(
    page_title="AI 소감문 작성",
    page_icon="📝",
    layout="centered"
)

# ---------------------------------
# 2. 디자인 설정
# ---------------------------------
st.markdown("""
<style>
    .main {
        background-color: #FFFFFF;
    }

    .title {
        text-align: center;
        color: #2457A7;
        font-size: 36px;
        font-weight: bold;
        margin-bottom: 10px;
    }

    .subtitle {
        text-align: center;
        color: #666666;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .section-title {
        color: #2457A7;
        font-size: 20px;
        font-weight: bold;
        margin-top: 20px;
    }

    div.stButton > button {
        background-color: #2864B4;
        color: white;
        border-radius: 8px;
        border: none;
        height: 48px;
        font-size: 17px;
        font-weight: bold;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #174783;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# 3. 제목
# ---------------------------------
st.markdown(
    '<div class="title">📝 AI 소감문 작성 도우미</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Gemini AI가 여러분의 경험을 바탕으로 소감문을 작성해 드립니다.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------------------------
# 4. 소감문 작성에 사용할 단어 30개
# ---------------------------------
word_groups = {
    "① 감사와 기쁨을 표현할 때": {
        "감사하다": "고마운 마음을 전할 때",
        "영광스럽다": "특별한 기회나 상을 받았을 때",
        "뿌듯하다": "노력한 만큼 좋은 결과를 얻었을 때",
        "감격스럽다": "깊이 감동하여 마음이 벅차오를 때",
        "기쁘다": "즐겁고 좋은 기분을 표현할 때",
        "행복하다": "충만한 만족감과 즐거움을 느꼈을 때"
    },

    "② 배움과 성장을 강조할 때": {
        "깨달음": "몰랐던 사실이나 이치를 새롭게 알게 되었을 때",
        "성장하다": "이전보다 한 단계 더 발전했을 때",
        "통찰력": "사물이나 현상을 깊이 바라보는 시각",
        "값지다": "돈으로 환산할 수 없을 만큼 소중한 경험",
        "유익하다": "실질적인 도움이나 이득이 되었을 때",
        "자양분": "앞으로의 발전에 밑거름이 되는 경험",
        "터닝포인트(전환점)": "생각이나 태도가 크게 바뀌는 계기",
        "시야": "세상을 바라보는 눈이나 생각의 범위"
    },

    "③ 과정과 노력을 되돌아볼 때": {
        "열정": "어떤 일에 온 마음을 다해 몰두했던 태도",
        "인내": "어려움이나 고비를 참고 견뎌낸 과정",
        "도전": "새로운 일에 용기 내어 뛰어든 경험",
        "협력(협동)": "여러 사람과 힘을 합쳐 결과를 만들어냈을 때",
        "우여곡절": "순탄치 않았던 여러 가지 과정과 사연",
        "헌신": "몸과 마음을 바쳐 애쓴 노력",
        "끈기": "쉽게 포기하지 않고 끝까지 밀고 나가는 힘",
        "시행착오": "실수를 겪으며 더 나은 방법을 찾아간 과정"
    },

    "④ 미래의 다짐과 포부를 밝힐 때": {
        "원동력": "앞으로 나아가게 만드는 힘",
        "도약": "더 높은 단계로 뛰어오르겠다는 의지",
        "밑거름": "미래의 성공을 위한 기초",
        "실천": "배운 것을 행동으로 옮기겠다는 다짐",
        "정진하다": "목표를 향해 꾸준히 나아가는 태도",
        "기여하다": "사회나 조직에 도움이 되는 사람이 되겠다는 포부",
        "발판": "다음 단계로 나아가기 위한 디딤돌",
        "초심": "처음 가졌던 순수하고 열정적인 마음가짐"
    }
}

# 단어와 설명을 하나로 정리
all_words = {}
for group in word_groups.values():
    all_words.update(group)

# ---------------------------------
# 5. 교육 정보 입력
# ---------------------------------
st.markdown(
    '<div class="section-title">📚 1. 어떤 교육에 참여했나요?</div>',
    unsafe_allow_html=True
)

education = st.text_input(
    "교육 종류",
    placeholder="예: 인공지능 교육, 진로 교육, 환경 교육, 바이브 코딩 교육"
)

# ---------------------------------
# 6. 글자 수 입력
# ---------------------------------
st.markdown(
    '<div class="section-title">🔢 2. 원하는 글자 수를 입력하세요.</div>',
    unsafe_allow_html=True
)

char_count = st.number_input(
    "소감문 글자 수 (공백 포함)",
    min_value=100,
    max_value=3000,
    value=500,
    step=50
)

st.caption("공백과 문장부호를 포함한 글자 수를 기준으로 합니다.")

# ---------------------------------
# 7. 핵심 단어 선택
# ---------------------------------
st.markdown(
    '<div class="section-title">💡 3. 소감문에 사용할 단어를 선택하세요.</div>',
    unsafe_allow_html=True
)

st.info("아래 30개 단어 중 최소 5개, 최대 20개를 선택해 주세요.")

for group_name, words in word_groups.items():
    with st.expander(group_name, expanded=True):
        for word, description in words.items():
            st.markdown(f"**{word}** : {description}")

selected_words = st.multiselect(
    "소감문에 포함할 단어 선택",
    options=list(all_words.keys()),
    max_selections=20,
    placeholder="사용할 단어를 선택하세요."
)

st.write(f"현재 선택한 단어: **{len(selected_words)}개 / 20개**")

# ---------------------------------
# 8. 간단한 소감 입력
# ---------------------------------
st.markdown(
    '<div class="section-title">✏️ 4. 간단한 소감을 작성해 주세요.</div>',
    unsafe_allow_html=True
)

simple_review = st.text_area(
    "간단한 소감 (선택사항)",
    placeholder="교육을 통해 새롭게 알게 된 점이나 기억에 남는 활동 등을 자유롭게 작성해 주세요.",
    height=150
)

st.caption("작성하지 않아도 AI가 자동으로 소감문을 만들어 줍니다.")

# ---------------------------------
# 9. Gemini AI 소감문 생성
# ---------------------------------
st.divider()

if st.button("✨ AI 소감문 작성하기", use_container_width=True):

    # 입력값 검사
    if not education.strip():
        st.warning("어떤 교육에 대한 소감문인지 입력해 주세요.")

    elif len(selected_words) < 5:
        st.warning("소감문에 사용할 단어를 최소 5개 선택해 주세요.")

    else:
        try:
            # Streamlit Secrets에서 API 키 가져오기
            api_key = st.secrets["gemini_api"]

            # Gemini 클라이언트 생성
            client = genai.Client(api_key=api_key)

            # 선택한 단어 정리
            keyword_text = ", ".join(selected_words)

            # 선택 단어 설명
            keyword_descriptions = "\n".join([
                f"- {word}: {all_words[word]}"
                for word in selected_words
            ])

            # 사용자 소감 처리
            if simple_review.strip():
                review_instruction = f"""
                사용자가 작성한 간단한 소감:
                {simple_review}

                위 내용을 중심으로 구체적이고 자연스럽게 확장해 주세요.
                사용자가 말하지 않은 구체적인 경험이나 사실을
                실제로 있었던 일처럼 지어내지 마세요.
                """
            else:
                review_instruction = """
                사용자가 간단한 소감을 입력하지 않았습니다.
                교육의 일반적인 의미와 배움, 성장, 앞으로의 다짐을
                중심으로 자연스러운 소감문을 작성해 주세요.
                구체적으로 확인되지 않은 활동을 지어내지 마세요.
                """

            # AI에게 전달할 프롬프트
            prompt = f"""
            당신은 학생들의 교육 소감문 작성을 도와주는 전문 작가입니다.

            다음 조건에 맞춰 교육 소감문을 작성해 주세요.

            [교육 정보]
            교육 종류: {education}

            [글자 수]
            목표 글자 수: {char_count}자
            반드시 공백을 포함하여 글자 수를 계산하세요.
            목표 글자 수에 최대한 가깝게 작성하세요.

            [반드시 포함할 핵심 단어]
            {keyword_text}

            [단어별 의미]
            {keyword_descriptions}

            선택된 단어를 모두 자연스럽게 활용하세요.
            단어를 억지로 나열하지 말고 문맥에 맞게 사용하세요.

            [사용자 소감]
            {review_instruction}

            [작성 스타일]
            1. 정중하고 격식 있는 문체를 사용하세요.
            2. 학교 제출용으로 적합하게 작성하세요.
            3. 교육에 참여한 이유와 배운 점을 자연스럽게 연결하세요.
            4. 교육을 통해 느낀 점과 변화된 생각을 표현하세요.
            5. 앞으로의 계획과 실천 의지를 포함하세요.
            6. 지나치게 어려운 표현은 사용하지 마세요.
            7. 제목이나 별도의 안내 문구 없이 소감문 본문만 작성하세요.
            8. 선택된 핵심 단어를 모두 포함하세요.
            9. 문단을 적절히 나누어 읽기 쉽게 작성하세요.

            최종 결과물은 소감문 본문만 출력하세요.
            """

            # 생성 중 표시
            with st.spinner("Gemini AI가 소감문을 작성하고 있습니다... 잠시 기다려 주세요."):

                response = client.models.generate_content(
                    model="gemini-3.8-flash",
                    contents=prompt
                )

                result = response.text.strip()

            if not result:
                st.error("AI가 결과를 생성하지 못했습니다. 다시 시도해 주세요.")

            else:
                # 결과 저장
                st.session_state["review_result"] = result
                st.session_state["target_count"] = char_count

                st.success("소감문 작성이 완료되었습니다!")

            client.close()

        except KeyError:
            st.error(
                "Gemini API 키를 찾을 수 없습니다. "
                "Streamlit Cloud의 Secrets 설정을 확인해 주세요."
            )

        except Exception as e:
            st.error(f"소감문 생성 중 오류가 발생했습니다: {e}")

# ---------------------------------
# 10. 소감문 결과 출력
# ---------------------------------
if "review_result" in st.session_state:

    st.divider()

    st.markdown(
        '<div class="section-title">📄 5. AI 소감문 작성 결과</div>',
        unsafe_allow_html=True
    )

    result = st.session_state["review_result"]

    # 실제 글자 수 계산 (공백 포함)
    actual_count = len(result)

    st.text_area(
        "작성된 소감문",
        value=result,
        height=350,
        disabled=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "실제 글자 수",
            f"{actual_count}자"
        )

    with col2:
        st.metric(
            "목표 글자 수",
            f"{st.session_state['target_count']}자"
        )

    if actual_count == st.session_state["target_count"]:
        st.success("목표 글자 수와 일치합니다!")
    else:
        st.caption(
            "AI 생성 결과는 목표 글자 수와 차이가 있을 수 있습니다. "
            "실제 글자 수를 확인해 주세요."
        )

    # ---------------------------------
    # 11. 복사 버튼
    # ---------------------------------
    st.markdown("### 📋 소감문 복사하기")

    # 브라우저의 클립보드 기능 사용
    safe_result = json.dumps(result, ensure_ascii=False)

    copy_html = f"""
    <html>
    <body>
        <button id="copyBtn" style="
            width:100%;
            height:48px;
            background-color:#2864B4;
            color:white;
            border:none;
            border-radius:8px;
            font-size:17px;
            font-weight:bold;
            cursor:pointer;
        ">
            📋 소감문 복사하기
        </button>

        <p id="status" style="
            text-align:center;
            font-size:14px;
            color:#2457A7;
        "></p>

        <script>
            const text = {safe_result};

            document.getElementById("copyBtn").addEventListener("click", async () => {{
                const status = document.getElementById("status");

                try {{
                    await navigator.clipboard.writeText(text);
                    status.innerText = "복사가 완료되었습니다!";
                }} catch (error) {{
                    status.innerText = "복사 권한을 확인해 주세요.";
                }}
            }});
        </script>
    </body>
    </html>
    """

    components.html(
        copy_html,
        height=90
    )

    st.caption("복사한 소감문을 한글, 워드 등에 붙여넣을 수 있습니다.")

# ---------------------------------
# 12. 하단 안내
# ---------------------------------
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#888888; font-size:13px;">
        📝 AI 소감문 작성 도우미<br>
        Gemini AI를 활용하여 나만의 소감문을 만들어 보세요!
    </div>
    """,
    unsafe_allow_html=True
)
