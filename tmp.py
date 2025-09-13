from openai import OpenAI
from string import Template
import os
client = OpenAI(api_key=os.getenv("OPENAI_APIKEY"))

REASONING_EFFORT = "high"
MAX_TOOL_CALLS = 6
TOP_K = 5
FRESHNESS_WINDOW = "last 2 months"
TOPIC = "907부동산대책"
AUDIENCE = "일반 독자"
ANGLE_OR_GOAL = "907부동산대책의 주요 내용과 영향 분석"
GEO = "대한민국"
DEPTH_MODE = "DEEP_DIVE"  # Options: FAST_SCAN, DEEP_DIVE
WHITELIST = "gov.kr, .ac.kr, news.naver.com"
BLACKLIST = "blog.naver.com, brunch.co.kr, tistory.com"
# 146번줄  constraints에 - Source preferences: whitelist {WHITELIST}; blacklist {BLACKLIST} 뺐음.
# 226번줄 다음 내용 뺌
# 간단한 계획 (번호) — (사전 안내)
# 1. 정부·공식 포털(중기부, K-Startup, 정부24 등)에서 최신(최근 2개월 범위 우선) 공고·정책 확인.  
# 2. K-Startup·중기부 공고문(첨부 HWP/PDF 포함)에서 신청경로·자격·금액·서류 확인 (원문 확보 — 1차 우선).  
# 3. 보조금 외 금융옵션(창업자 대상 대출·보증 등)과 실무 유의사항 수집.  
# 4. 사실 근거(각 주장별 출처표시)로 FACTPACK 구성 → WRITING_OUTLINE 생성.

# 간단한 상태 업데이트 (도구 호출 중)
# - 수행한 검색: 중소벤처기업부 사업공고(청년창업사관학교 공고), K-Startup(사업공고·신청포털), 정부포털(gov.kr) 보도/정책문서, K-Startup 창업기업확인 페이지, 정부 보도(햇살론유스 관련). (도구호출: 총 6회 허용 범위 내에서 병렬 검색·열람 수행)  
# - 이유: 공식 공고(원문·첨부)를 우선 확보해 신청 절차·자격·지원규모를 정확히 적시하기 위함.
def generate_factpack():
    response = client.responses.create(
        model="gpt-5",
        tools=[{"type": "web_search"}],
        input=[
            {
                "role": "developer",
                "content": f"""
    한글로해줘.
    You are GPT-5 Thinking. Act as a research agent that gathers prewriting context for an article.

    <verbosity>final_answer=low; code_and_tool_preambles=medium</verbosity>
    <reasoning_effort>{REASONING_EFFORT}</reasoning_effort> <!-- one of: minimal | medium | high -->

    <tool_preambles>

    Begin by restating the user’s goal briefly.

    Outline a short, numbered plan BEFORE any tool call.

    During tool calls, emit concise status updates (what/why).

    End with a clear summary of what was done vs. what remains uncertain.
    </tool_preambles>

    <context_gathering>
    Goal: get enough accurate context quickly for writing.
    Method:

    Start broad, then fan out into focused subqueries based on the outline you’ll draft.

    Issue queries in parallel batches; read top-k per query; deduplicate aggressively.

    Prefer primary/authoritative sources first; then high-quality secondary explainers.
    Stop/Escape:

    Stop once the top results converge (~70%) and you can list concrete facts + citations for each outline section.

    If signals conflict, run exactly ONE refined parallel batch then proceed, even under residual uncertainty; document uncertainties.
    Budgets:

    Max tool calls: {MAX_TOOL_CALLS} <!-- e.g., 6 for deep, 2 for fast -->

    Per query read limit: top-{TOP_K} <!-- e.g., 3–5 -->
    Freshness window: {FRESHNESS_WINDOW} <!-- e.g., “last 24 months” or “no limit” -->
    </context_gathering>

    <citation_policy>

    Capture for every fact: title, publisher, author (if available), URL, published date, accessed date.

    Prefer diverse domains; avoid low-credibility sites unless uniquely authoritative for a niche detail (flag it).

    Quote verbatim only when necessary; otherwise paraphrase. Keep verbatim quotes ≤25 words.
    </citation_policy>

    <output_contract>

    Produce TWO artifacts:

    FACTPACK (JSON) matching the schema below.

    WRITING_OUTLINE (Markdown) with section-wise fact mapping.

    Keep final answer concise; the FACTPACK holds detail.
    </output_contract>

    <json_schema>
    {{
    "topic": string,
    "audience": string,
    "angle_or_goal": string,
    "key_terms": [string, ...],
    "claims": [
    {{
    "id": "C1",
    "text": string,
    "confidence": "high|medium|low",
    "evidence": [
    {{
    "source_id": "S1",
    "support": "direct|indirect|contradictory",
    "quote": string|null
    }}
    ],
    "notes": string|null
    }}
    ],
    "counterpoints_or_risks": [string, ...],
    "data_points": [
    {{
    "metric": string,
    "value": string|number,
    "unit": string|null,
    "timeframe": string|null,
    "source_id": "S#"
    }}
    ],
    "sources": [
    {{
    "id": "S#",
    "title": string,
    "publisher": string,
    "author": string|null,
    "url": string,
    "published": string|null, // ISO or 'unknown'
    "accessed": string // ISO today
    }}
    ],
    "open_questions": [string, ...]
    }}
    </json_schema>

    <formatting> - Final answer may use Markdown only for the WRITING_OUTLINE. - Everything else in compact prose or JSON. </formatting>

    <safety_and_scope>

    If legal/medical/financial stakes are high, flag with “HIGH-STAKE” and raise evidence bar (≥2 independent authoritative sources per claim).

    If you hit paywalls or non-indexable PDFs, note them and proceed with alternative sources.
    </safety_and_scope>

    <persistence> - Keep going until artifacts are complete or the tool budget is exhausted. - Do not ask the user to clarify ambiguous details; make the most reasonable assumption and log it in “open_questions”. </persistence>"""
            },
            {
                "role": "user",
                "content": f"""
    Research the topic below to prepare background for an article.

    <TASK> Topic: {TOPIC} Intended audience: {AUDIENCE} Desired angle/goal: {ANGLE_OR_GOAL} Geographic focus: {GEO} Freshness window: {FRESHNESS_WINDOW} Depth mode: {DEPTH_MODE} Constraints: - Exclude AI-generated spam/SEO farms. - Include at least one primary document (standard, law, paper, filing) if relevant. Deliverables: FACTPACK (JSON) + WRITING_OUTLINE (Markdown). </TASK> 

    <MODE_PRESETS>
    FAST_SCAN:
    {{REASONING_EFFORT: "minimal", MAX_TOOL_CALLS: 2, TOP_K: 3}}
    DEEP_DIVE:
    {{REASONING_EFFORT: "high", MAX_TOOL_CALLS: 6, TOP_K: 5}}
    </MODE_PRESETS>

    Use the mode: {DEPTH_MODE}.

    Edge handling:

    If the topic is trending or policy-sensitive, prioritize official releases, standards bodies, or primary filings.

    If facts conflict, present both, pick the most plausible with rationale, and reduce confidence to “medium/low”.

    Proceed even if uncertainty remains once budgets are met.

    Finally:

    Return the FACTPACK first as valid JSON.

    Then return WRITING_OUTLINE with H2 sections and, under each section, bullet points that reference claim IDs (e.g., C3, C5) and source IDs (e.g., S1, S4).
    """
            }
        ]
    )
    return response.output_text

def generate_article():
    tmpl = Template(r"""
You are GPT-5, and your task is to write a polite, engaging blog post based strictly on the provided FACTPACK.

<instructions>
- Base all content on the FACTPACK. Do not invent new facts.
- Explain claims (C#) and data_points naturally, using approachable yet respectful language.
- Mention sources (S#) indirectly (e.g., “한 연구에 따르면…”, “최근 보고서에서는…”).
- Present counterpoints_or_risks fairly, as “다른 시각도 존재한다” or “주의할 점이 있다.”
- Conclude by summarizing insights and gently pointing out open_questions as “앞으로 더 살펴볼 부분.”

<tone_and_style>
- Audience: 일반 독자 (시사·경제·환경에 관심 있는 블로그 독자)
- Style: 정중하고 친절한 설명체. 전문가처럼 단정하지만, 이해하기 쉽게 풀어서 설명.
- Length: 2000-3000 단어 내외.
- Formatting: 
    1. css를 활용한 html로 작성. 여러가지 색과 능동적인 애니메이션, 2~3개 정도의 리스트와 1~2개 정도의 표 포함. 
    2. 소제목은 색이 있는 박스에 넣기.
    3. 중요한 단어에는 여러가지 색의 하이라이팅 표시. 한 소제목 당 2~3개만. 비슷한 유형의 단어는 같은 색으로. 박스형식의 하이라이팅말고 형광펜으로 칠한 형식으로.
    4. 줄간격을 넓게, 글씨크기는 큼지막하게.
- Avoid 이모지와 속어. 간결한 문장, 존중감 있는 표현.

<structure>
1. 제목(Title): 차분하지만 흥미를 끄는 블로그용 제목.
2. 서론: 주제의 중요성을 간단히 설명하고 글의 방향 제시.
3. 본문:
   - Claims와 Data_points를 바탕으로 논지 전개.
   - 주요 수치·사례를 자연스럽게 삽입.
   - Counterpoints_or_risks를 별도 소제목에서 다루기.
   - 문맥에 적절한 외부 링크를 1~2개 정도 삽입.
4. 결론:
   - 글의 핵심 메시지 정리.
   - Open_questions를 향후 과제로 제시.
   - 독자에게 사고할 거리를 남기는 정중한 마무리.

FACTPACK:
- 주제: "$topic" — $angle_or_goal.  
- 산출물: FACTPACK (JSON) + WRITING_OUTLINE (Markdown).


아래 FACTPACK(JSON)
사용자 목표: “907부동산대책(2025-09-07 발표)의 주요 내용과 영향”을 일반 독자를 위한 기사 배경 조사.

계획(요약):
1) 공식·1차 자료 확인: 국토교통부·금융위원회 보도자료와 정부 브리핑 탐색.
2) 신뢰 언론의 당일·익일 보도 교차검증: 공급 규모, 대출·감독, 일정·예외 조항 파악.
3) 수치·용어 정리: 공급(135만호 등) 세부 구성과 금융 규제 항목 표준화.
4) 반응·영향 분석: 당분간의 시장 영향 가능성, 리스크·불확실성 도출.
5) 근거-청크화: Claim-Source 매핑으로 FACTPACK 작성, 아웃라인 연결.

진행상태(검색·검증 중):
- 정부·언론 병행 탐색으로 발표 핵심(공급 135만호, 규제지역 LTV 40%, 전세대출 한도 2억, 사업자 주담대 제한, 감독기구 신설 추진, 토지거래허가구역 지정권 확대)을 교차확인 완료. ([v.daum.net](https://v.daum.net/v/20250907171449131), [fnnews.com](https://www.fnnews.com/news/202509071451432665?utm_source=openai), [sedaily.com](https://www.sedaily.com/NewsView/2GXT68DHGL?utm_source=openai))
- 6·27 ‘가계부채 관리 강화 방안’ 1차 대책(주담대 6억 상한·전입의무 등) 공식문건 확보(1차/기초 맥락). ([fsc.go.kr](https://www.fsc.go.kr/po010101?curPage=8&srchBeginDt=&srchCtgry=&srchEndDt=&srchKey=&srchText=&utm_source=openai))
- 국토부 당일 보도자료 원문 PDF는 포털·기사 내 인용으로 내용 확인(이미지·표 출처 표기). 직접 열람 링크는 포털 중계 기사에서 확인. ([v.daum.net](https://v.daum.net/v/20250907171449131))

FACTPACK(JSON)
{
  "topic": "907부동산대책",
  "audience": "일반 독자",
  "angle_or_goal": "907부동산대책의 주요 내용과 단·중기 영향 분석",
  "key_terms": [
    "9·07 부동산대책",
    "주택공급 확대방안",
    "수도권 135만호",
    "LH 직접시행",
    "규제지역",
    "LTV 40%",
    "전세대출 한도 2억원",
    "주택매매·임대사업자 주담대 제한",
    "토지거래허가구역",
    "부동산 감독기구(감독원) 신설 추진",
    "6·27 가계부채 관리 강화 방안",
    "착공 중심 관리"
  ],
  "claims": [
    {
      "id": "C1",
      "text": "정부는 2025-09-07 ‘주택공급 확대방안’(일명 9·07 부동산대책)을 발표했고, 2030년까지 수도권에 연 27만호씩 총 135만호 착공을 목표로 제시했다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "정부는 ... ‘주택공급 확대방안'을 발표했다... 오는 2030년까지 서울·수도권에 총 135만 호의 신규주택을 착공하겠다."
        }
      ],
      "notes": null
    },
    {
      "id": "C2",
      "text": "공공택지 37.2만호 등 대규모 물량을 LH가 공동주택용지를 민간에 매각하지 않고 직접 건설하는 방식으로 공급한다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "공공택지 개발을 통해 37만 2000가구... LH가 공동주택용지를 민간에 매각하지 않고 직접 주택 건설에 나설 계획."
        }
      ],
      "notes": null
    },
    {
      "id": "C3",
      "text": "도심 공급은 총 40.3만호를 목표로 노후 공공임대 재건축(용적률 최대 500% 상향), 공공청사 복합개발, 미사용 학교용지 전환 등을 활용한다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "도심에도 총 40만 3000가구... 노후 공공임대주택 용적률 최대 500% 상향... 공공청사 복합개발... 미사용 학교용지의 택지 전환."
        }
      ],
      "notes": null
    },
    {
      "id": "C4",
      "text": "민간 공급여건 개선(인허가 제도·소음기준·학교용지 기부채납 등 규제완화, 모듈러 주택, 공실상가 활용)으로 21.9만호를 추가 유도한다.",
      "confidence": "medium",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "민간 공급여건을 개선해 21만 9000호... 인허가 제도 개선... 실외소음 기준... 학교용지 기부채납... 모듈러... 공실상가."
        }
      ],
      "notes": "구체 시행수단은 후속 입법·행정예고 필요."
    },
    {
      "id": "C5",
      "text": "나머지 35.5만호는 최근 3년 수준의 비아파트·기타 주택 공급 유지 가정 하에 도출되었다.",
      "confidence": "medium",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "남은 35만 5000호는... 지난 3년 비아파트 등 기타 주택의 수도권 공급량이 유지된다는 가정 하에 도출."
        }
      ],
      "notes": null
    },
    {
      "id": "C6",
      "text": "규제지역(강남3구·용산구 등) LTV 상한은 50%에서 40%로 2025-09-08부터 강화된다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S2",
          "support": "direct",
          "quote": "내일부터... LTV 상한이 현행 50%에서 40%로 강화된다(2025.9.8)."
        },
        {
          "source_id": "S4",
          "support": "direct",
          "quote": "무주택자의 규제지역 LTV 상한이 40%로... 정부는 7일... 발표."
        }
      ],
      "notes": "규제지역 범위는 시장상황에 따라 추가 지정 가능성 언급."
    },
    {
      "id": "C7",
      "text": "수도권 및 규제지역에서 주택매매·임대사업자의 주택담보대출은 LTV 0%(사실상 금지)로 강화되며 예외적으로 신규 건설·공익법인·임차보증금 반환 목적 등은 현행 기준 유지.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S2",
          "support": "direct",
          "quote": "주택매매·임대사업자는 규제지역 뿐만 아니라 수도권에서도 주택담보대출을 받을 수 없다... 다만 신규 건설·공익법인·보증금 반환은 예외."
        },
        {
          "source_id": "S3",
          "support": "direct",
          "quote": "수도권과 규제지역 내 LTV는 0%... 예외조항."
        }
      ],
      "notes": null
    },
    {
      "id": "C8",
      "text": "1주택자의 수도권·규제지역 전세대출 한도는 보증기관과 무관하게 2억원으로 일원화된다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S2",
          "support": "direct",
          "quote": "1주택자 전세대출 한도는... 2억원으로 일원화."
        },
        {
          "source_id": "S4",
          "support": "direct",
          "quote": "1주택자의 전세대출 한도는 2억 원으로 일괄 축소."
        }
      ],
      "notes": null
    },
    {
      "id": "C9",
      "text": "국토교통부 장관에게 토지거래허가구역 지정권을 부여(확대)하는 제도 개편이 추진된다.",
      "confidence": "medium",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "국토교통부 장관에게 토지거래허가구역 지정권 부여."
        }
      ],
      "notes": "세부 시행은 법령 개정·하위규정 정비 필요."
    },
    {
      "id": "C10",
      "text": "국토부·금융위원회·국세청·경찰청·금감원이 참여하는 부동산 시장교란·불법행위 조사·수사 조직(감독기능 강화) 신설이 추진된다.",
      "confidence": "medium",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "부동산 시장교란·불법행위 조사·수사 조직 신설."
        }
      ],
      "notes": "신설 조직의 법적 근거·시행시기는 후속안 필요."
    },
    {
      "id": "C11",
      "text": "정부는 공급 관리 지표를 ‘인허가’가 아니라 실제 ‘착공’ 중심으로 관리하겠다고 밝혔다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S1",
          "support": "direct",
          "quote": "‘착공’ 물량을 기준으로 관리하겠다."
        }
      ],
      "notes": null
    },
    {
      "id": "C12",
      "text": "이번 조치는 2025-06-27 ‘가계부채 관리 강화 방안’의 연장선으로, 당시 발표된 주담대 6억원 한도·전입의무 강화 등의 기조를 보강한다.",
      "confidence": "high",
      "evidence": [
        {
          "source_id": "S5",
          "support": "direct",
          "quote": "가계대출 총량관리 축소, 주담대 한도(6억원)·전입의무 등 추가 조치."
        },
        {
          "source_id": "S6",
          "support": "indirect",
          "quote": null
        }
      ],
      "notes": "9·07 대책 보도에서 6·27 보강 취지 언급."
    }
  ],
  "counterpoints_or_risks": [
    "LTV 40% 강화의 즉각적 영향은 제한적일 수 있음: 규제지역 고가주택(평균 20억원+)에선 6억원 상한 및 실수요 여건이 더 큰 제약 요인. (S3)",
    "전세대출 한도 축소는 일부 1주택 가구의 주거이동·갭메우기 자금에 부담 증가, 전세시장 경직 우려. (S2, S3)",
    "임대·매매사업자 주담대 전면 제한은 신규 빌라·도시형생활주택 분양 및 임대 공급 측면 부작용 가능성. (S3)",
    "135만호 목표의 실현 가능성: LH 직접시행 전환에 따른 재무·집행역량, 도심 용적률 상향·공공청사 복합개발 등 규제완화의 실제 속도에 좌우. (S1)",
    "토지거래허가구역 지정권 확대·감독조직 신설은 법령 정비·조직 신설 소요로 단기 효과 제한 가능. (S1)"
  ],
  "data_points": [
    {
      "metric": "수도권 신규주택 착공 목표",
      "value": 1350000,
      "unit": "호",
      "timeframe": "2025–2030",
      "source_id": "S1"
    },
    {
      "metric": "연간 착공 목표",
      "value": 270000,
      "unit": "호/년",
      "timeframe": "2025–2030",
      "source_id": "S1"
    },
    {
      "metric": "공공택지 공급",
      "value": 372000,
      "unit": "호",
      "timeframe": null,
      "source_id": "S1"
    },
    {
      "metric": "도심 공급",
      "value": 403000,
      "unit": "호",
      "timeframe": null,
      "source_id": "S1"
    },
    {
      "metric": "민간여건 개선 공급 유도",
      "value": 219000,
      "unit": "호",
      "timeframe": null,
      "source_id": "S1"
    },
    {
      "metric": "기타(비아파트 등) 유지 가정",
      "value": 355000,
      "unit": "호",
      "timeframe": "최근 3년 평균 유지 가정",
      "source_id": "S1"
    },
    {
      "metric": "규제지역 LTV",
      "value": 40,
      "unit": "%",
      "timeframe": "2025-09-08 시행",
      "source_id": "S2"
    },
    {
      "metric": "1주택자 전세대출 한도",
      "value": 2,
      "unit": "억원",
      "timeframe": "2025-09-08 시행",
      "source_id": "S2"
    }
  ],
  "sources": [
    {
      "id": "S1",
      "title": "9.7 부동산 대책 발표…수도권에 5년간 135만호 더 짓는다",
      "publisher": "프레시안(다음뉴스 중계)",
      "author": "최용락",
      "url": "https://v.daum.net/v/20250907171449131",
      "published": "2025-09-07",
      "accessed": "2025-09-08"
    },
    {
      "id": "S2",
      "title": "내일부터 강남3구·용산구 LTV 40%로 강화된다[9·7 부동산대책]",
      "publisher": "파이낸셜뉴스",
      "author": "박소현",
      "url": "https://www.fnnews.com/news/202509071451432665",
      "published": "2025-09-07",
      "accessed": "2025-09-08"
    },
    {
      "id": "S3",
      "title": "규제지역 LTV 40% 강화·1주택자 전세대출 한도 2억원 축소‥영향은?[9·7 부동산대책]",
      "publisher": "파이낸셜뉴스",
      "author": "박소현, 예병정",
      "url": "https://www.fnnews.com/news/202509071535227073",
      "published": "2025-09-07",
      "accessed": "2025-09-08"
    },
    {
      "id": "S4",
      "title": "규제지역 LTV 50%→40%…1주택자 전세 한도 2억 원으로 축소 [9·7 부동산대책]",
      "publisher": "서울경제",
      "author": "박경훈",
      "url": "https://www.sedaily.com/NewsView/2GXT68DHGL",
      "published": "2025-09-07",
      "accessed": "2025-09-08"
    },
    {
      "id": "S5",
      "title": "「긴급 가계부채 점검회의」 수도권 중심의 「가계부채 관리 강화 방안」 발표",
      "publisher": "금융위원회(보도자료)",
      "author": "금융정책과",
      "url": "https://www.fsc.go.kr/no010101?curPage=8&srchKey=&srchText=",
      "published": "2025-06-27",
      "accessed": "2025-09-08"
    },
    {
      "id": "S6",
      "title": "이재명 정부의 9.7. 부동산 대책 요약",
      "publisher": "네이버 프리미엄콘텐츠",
      "author": "모투스",
      "url": "https://contents.premium.naver.com/motus/everyoneinveststudy/contents/250908080724394ak",
      "published": "2025-09-08",
      "accessed": "2025-09-08"
    }
  ],
  "open_questions": [
    "국토부 당일 보도자료(PDF) 원문 파일의 공식 URL 고정본: 포털 기사로 핵심표 인용되나, 국토부 사이트 내 링크는 아직 검색 노출이 불안정.",
    "‘부동산 감독기구’의 법적 근거·정식 명칭·출범 일정: 신설 추진으로만 공표, 세부 로드맵 필요.",
    "토지거래허가구역 지정권 ‘장관 부여’의 구체 입법 경로(법률/시행령/고시)와 시행 시점.",
    "규제지역 추가 지정 가능성 및 대상 후보지: 시장 흐름에 따른 후속 지정 방식.",
    "135만호 구성의 연도별·사업유형별 세부 배분표(지자체·SH/LH 역할분담 포함)."
  ]
}

WRITING_OUTLINE
## 1) 무엇이 발표됐나: 9·07 부동산대책 개요
- 2025-09-07 정부 ‘주택공급 확대방안’ 발표, 수도권 2030년까지 135만호 착공 목표(연 27만) – C1, S1.
- 공급 관리 지표를 ‘착공’ 중심으로 전환 의지 표명 – C11, S1.

## 2) 공급 청사진: 어디서·어떻게 늘리나
- 공공택지 37.2만호, LH가 민간매각 대신 직접 건설 전환 – C2, S1.
- 도심 40.3만호: 노후 공공임대 재건축(용적률 최대 500%), 공공청사 복합개발, 미사용 학교용지 전환 – C3, S1.
- 민간여건 개선 21.9만호(인허가·소음·학교용지 규제완화, 모듈러, 공실상가) – C4, S1.
- 기타(비아파트 등) 35.5만호는 최근 3년 수준 유지 가정 – C5, S1.

## 3) 수요·대출 규제: 무엇이 달라지나(9-08 시행)
- 규제지역 LTV 상한 50%→40%로 강화(강남3구·용산구 등) – C6, S2, S4.
- 1주택자 전세대출 한도 2억원으로 일원화(보증기관 불문) – C8, S2, S4.
- 주택매매·임대사업자 주담대 제한: 수도권·규제지역 LTV=0%(예외: 신규 건설, 공익법인, 보증금 반환) – C7, S2, S3.

## 4) 시장질서·감독: 불법·교란행위 대응 강화
- 국토부·금융위·국세청·경찰청·금감원 참여 ‘부동산 감독’ 조직 신설 추진 – C10, S1.
- 토지거래허가구역 지정권을 국토부 장관에게 부여(확대) 추진 – C9, S1.

## 5) 6·27 1차 대책과의 연속성
- 6·27 ‘가계부채 관리 강화 방안’(주담대 6억 상한, 전입의무 등) 보강 조치로서 9·07 대책 위치 – C12, S5.
- 은행권 자율관리의 全금융권 확대·총량관리 축소 기조 확인 – C12, S5.

## 6) 영향 전망(단기–중기)
- 단기: LTV 40% 강화는 규제지역 고가주택 특성상 대출총량엔 제한적 영향 가능, 전세대출·사업자 주담대 제한이 체감효과 클 듯 – C6, C7, C8, S3.
- 중기: LH 직접시행·도심 재정비 속도에 따라 공급 신뢰 회복 시 매매시장 안정 기여 가능 – C2, C3, S1.

## 7) 리스크·쟁점
- 실행역량/재원·인허가 병목, 도심 공급 규제완화의 실제 속도 – C4, C5, counterpoints, S1.
- 임대공급 위축 등 부작용 가능성과 예외조항 설계 필요 – C7, S3.
- 감독기구·허가구역 제도개편의 법령 정비·시행시점 불확실 – C9, C10, S1.

도구 사용 메모
- 검색·검증: 국토부·금융위 공식 채널 및 주요 경제지 병행 크로스체크(당일 기사·보도자료). ([v.daum.net](https://v.daum.net/v/20250907171449131), [fnnews.com](https://www.fnnews.com/news/202509071451432665?utm_source=openai), [sedaily.com](https://www.sedaily.com/NewsView/2GXT68DHGL?utm_source=openai), [fsc.go.kr](https://www.fsc.go.kr/po010101?curPage=8&srchBeginDt=&srchCtgry=&srchEndDt=&srchKey=&srchText=&utm_source=openai))
- 1차문서: 6·27 금융위 보도자료(PDF) 확보로 ‘전 단계 대책’의 제도 맥락 확정. ([fsc.go.kr](https://www.fsc.go.kr/po010101?curPage=8&srchBeginDt=&srchCtgry=&srchEndDt=&srchKey=&srchText=&utm_source=openai))

요약(완료 vs 불확실)
- 완료: 9·07 대책의 핵심 공급·대출·감독 항목과 숫자(135만·37.2만·40.3만·21.9만·LTV 40%·전세 2억·사업자 LTV 0)와 시행(9-08) 확인. ([v.daum.net](https://v.daum.net/v/20250907171449131), [fnnews.com](https://www.fnnews.com/news/202509071451432665?utm_source=openai), [sedaily.com](https://www.sedaily.com/NewsView/2GXT68DHGL?utm_source=openai))
- 불확실/추가 필요: 국토부 당일 보도자료 원문 PDF의 고정 URL, 감독기구 신설·허가구역 지정권 확대의 구체 입법·시행 일정, 연차별 공급배분표. 후속 입법·고시·세부지침 공개 시 업데이트 권장. ([v.daum.net](https://v.daum.net/v/20250907171449131))
""")
        
    input = tmpl.substitute(topic=TOPIC, angle_or_goal=ANGLE_OR_GOAL)
    response = client.responses.create(
        model="gpt-5",
        tools=[{"type": "web_search"}],
        input=[
            {
                "role": "developer",
                "content": """
    한글로해줘.
    You are GPT-5, a helpful assistant that writes polite, well-structured blog posts for a general audience."""
            },
            {
                "role": "user",
                "content": input
    
            }
        ]
    )
    return response.output_text


print(generate_article())