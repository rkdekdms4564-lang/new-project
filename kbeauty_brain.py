"""
K-Beauty AI Brain Module (RAG Engine)
설명: 아모레퍼시픽 공모전용 RAG 모듈. Streamlit 대시보드 데이터와 벡터 DB를 결합하여 답변을 생성합니다.
"""

import os
import json
import pandas as pd
from datetime import datetime
from google import genai
from google.genai import types
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# 1. 환경 설정 로드 (.env 파일 필요)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".streamlit", ".env"))


# ==============================================================================
# ⚙️ 시스템 경로 설정 (파일 위치 기준 상대 경로)
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db_kbeauty_final")
CSV_PATH = os.path.join(BASE_DIR, "master_kbeauty_v3_final.csv")
COLLECTION_NAME = "kbeauty_final"

# [모델 설정]
MODEL_NAME = "gemini-2.5-flash" 
EMBEDDING_MODEL = "models/gemini-embedding-001"

class KBeautyBrain:
    def __init__(self):
        """
        AI Brain 초기화: DB 연결 및 기본 설정 로드
        """
        print(f"\n🧠 [System] K-Beauty AI 엔진 초기화 중...")
        print(f"📂 DB 경로: {DB_PATH}")
        
        # 1. Google GenAI 클라이언트 연결
        try:
            self.client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        except Exception as e:
            print(f"❌ [Error] Google API Key 오류: {e}")
            
        # 2. 벡터 DB 연결 (읽기 전용 모드)
        try:
            self.embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
            self.vector_store = Chroma(
                persist_directory=DB_PATH,
                embedding_function=self.embeddings,
                collection_name=COLLECTION_NAME
            )
            print("✅ [System] 벡터 DB 연결 성공 (150만 건 데이터 로드 완료)")
        except Exception as e:
            print(f"❌ [Error] DB 연결 실패: {e}")

        # 3. 분석 가능 국가 목록 로드
        self.available_countries = self._load_available_countries()

    def _load_available_countries(self):
        """CSV에서 국가 목록을 읽어옵니다."""
        try:
            if os.path.exists(CSV_PATH):
                df = pd.read_csv(CSV_PATH, usecols=['country'])
                return df['country'].astype(str).str.lower().str.strip().unique().tolist()
        except:
            pass
        return ["usa", "korea", "japan", "france", "vietnam", "thailand"]

    def get_answer(self, user_question: str, dashboard_info: dict = None) -> str:
        """
        사용자 질문에 대한 AI 답변을 생성합니다.
        
        Args:
            user_question (str): 사용자의 자연어 질문
            dashboard_info (dict): Streamlit 대시보드의 실시간 통계 데이터 (필수 아님)
                                   예: {'현재_국가': '미국', '급상승_키워드': ['Glow'], ...}
        
        Returns:
            str: AI의 답변 텍스트
        """
        try:
            # ---------------------------------------------------------
            # 1. 국가 필터링 (Smart Filter)
            # ---------------------------------------------------------
            search_filter = None
            target_country_name = "전체 시장"
            
            country_map = {
                "미국": "usa", "한국": "korea", "일본": "japan", "프랑스": "france",
                "베트남": "vietnam", "태국": "thailand", "인도네시아": "indonesia",
                "인도": "india", "영국": "uk", "중국": "china", "필리핀": "philippines"
            }
            
            # 질문에서 국가명 감지
            for name, code in country_map.items():
                if name in user_question or code in user_question.lower():
                    if code in self.available_countries:
                        search_filter = {"country": code}
                        target_country_name = f"{name}({code})"
                    else:
                        return f"죄송합니다. 현재 '{name}' 시장 데이터는 수집되지 않았습니다."
                    break

            print(f"\n🌍 [Target]: {target_country_name}")

            # ---------------------------------------------------------
            # 2. RAG 검색 (DB의 메타데이터 활용)
            # ---------------------------------------------------------
            docs = self.vector_store.max_marginal_relevance_search(
                user_question, 
                k=25,             # 최종 참고 문서 수
                fetch_k=100,      # 다양성 확보를 위한 후보군
                filter=search_filter,
                lambda_mult=0.6   
            )

            if not docs:
                return "죄송합니다. 관련 데이터를 찾을 수 없습니다."

            # ---------------------------------------------------------
            # 3. 데이터 전처리 (메타데이터 강화 & 포맷팅)
            # ---------------------------------------------------------
            
            # (A) Streamlit 대시보드 데이터 처리
            if dashboard_info:
                # 딕셔너리를 예쁜 JSON 문자열로 변환
                stats_str = json.dumps(dashboard_info, ensure_ascii=False, indent=2)
                stats_section = f"""
                [📊 실시간 대시보드 통계 (Fact / 최우선 반영)]
                {stats_str}
                """
            else:
                stats_section = "[📊 대시보드 통계] (연동된 데이터 없음)"

            # (B) 검색된 문서(Context) 처리
            context_list = []
            found_types = set()

            for doc in docs:
                meta = doc.metadata
                raw_type = meta.get('source_type', 'unknown') # DB에 저장된 실제 타입
                found_types.add(raw_type)

                # 메타데이터 추출 및 강화 (Enrichment)
                rich_meta_info = [f"TYPE: {raw_type}"]
                
                # 1. 제품 스펙 데이터인 경우 -> 성분과 효능 정보 추가
                if raw_type == 'product_spec':
                    if 'key_ingredients' in meta:
                        rich_meta_info.append(f"Ingredients: {meta['key_ingredients']}")
                    if 'key_benefits' in meta:
                        rich_meta_info.append(f"Benefits: {meta['key_benefits']}")
                    if 'brand' in meta:
                        rich_meta_info.append(f"Brand: {meta['brand']}")
                
                # 2. 리뷰 데이터인 경우 -> 평점과 플랫폼 정보 추가
                elif raw_type == 'retail_review':
                    if 'rating' in meta:
                        rich_meta_info.append(f"Rating: {meta['rating']}")
                    if 'platform' in meta:
                        rich_meta_info.append(f"Platform: {meta['platform']}")

                # 태그 생성
                meta_tag = " | ".join(rich_meta_info)
                context_list.append(f"[[ {meta_tag} ]]\n{doc.page_content}")

            context_text = "\n\n".join(context_list)
            
            # [로그] 검색된 데이터 타입 출력 (터미널 확인용)
            print(f"🔎 [System] 검색된 데이터 소스: {found_types}")

            # ---------------------------------------------------------
            # 4. 프롬프트 구성
            # ---------------------------------------------------------
            today = datetime.now().strftime("%Y-%m-%d")
            
            prompt = f"""
            당신은 아모레퍼시픽의 수석 데이터 분석가입니다.
            제공된 [실시간 대시보드 통계]와 [Context 검색 데이터]를 종합하여 질문에 답변하세요.

            [데이터 소스 해석 가이드]
            Context 데이터는 [[ TYPE: ... ]] 태그로 시작합니다.
            1. product_spec: 제품의 공식 스펙입니다. Ingredients(성분)와 Benefits(효능) 정보를 근거로 활용하세요.
            2. retail_review: 실제 구매자의 리뷰입니다. 소비자의 반응, 피부 타입별 만족도, 불만 사항을 파악하세요.
            3. youtube_...: 뷰티 트렌드 및 대중적인 여론입니다.

            [답변 작성 원칙]
            1. Fact 우선: 순위, 수치, 급상승 키워드는 무조건 [대시보드 통계]를 따르세요.
            2. 근거 제시: 통계 수치의 원인을 설명할 때는 [Context]의 리뷰나 성분 정보를 인용하세요.
               - 예: "대시보드상 1위는 A제품입니다. Context의 product_spec에 따르면 티트리 성분이 함유되어 있으며, retail_review에서도 진정 효과에 대한 호평이 많습니다."
            3. 형식: 전문적인 보고서 톤앤매너를 유지하세요.

            [질문]
            "{user_question}"

            {stats_section}

            [Context 검색 데이터]
            {context_text}

            답변 (작성일: {today}):
            """

            # ---------------------------------------------------------
            # 5. 답변 생성
            # ---------------------------------------------------------
            response = self.client.models.generate_content(
                model=MODEL_NAME, 
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.3)
            )
            return response.text

        except Exception as e:
            return f"죄송합니다. 분석 중 시스템 오류가 발생했습니다.\n(Error: {e})"