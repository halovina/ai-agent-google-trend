import os
import pandas as pd
from pytrends.request import TrendReq
from googlesearch import search
from google.adk.agents.llm_agent import LlmAgent

# --- KONFIGURASI API KEY ---
# Pastikan GOOGLE_API_KEY sudah di-set di environment variables
# if "GOOGLE_API_KEY" not in os.environ:
#     os.environ["GOOGLE_API_KEY"] = "MASUKKAN_API_KEY_GEMINI_ANDA_DISINI"

# --- agent tools ---

def get_google_trends_summary(region='ID'):
    """
    Mengambil data Trending Search terbaru dari Google Trends,
    membuat summary menggunakan Pandas DataFrame, dan mengembalikan datanya.
    
    Args:
        region (str): Kode negara (default 'ID' untuk Indonesia).
    """
    try:
        pytrends = TrendReq(hl='id-ID', tz=420) # 420 untuk WIB
        
        # Mengambil data trending real-time atau daily
        # Disini kita ambil daily trends
        trending_data = pytrends.trending_searches(pn=region.lower())
        
        # Menggunakan PANDAS untuk membuat dataframe dan summary
        df = pd.DataFrame(trending_data)
        df.columns = ['Top Keywords']
        
        # Tambahkan kolom dummy untuk simulasi 'Search Volume' (karena trending_searches raw tidak ada volume)
        # Dalam kasus nyata, Anda bisa menggunakan pytrends.interest_over_time()
        df['Rank'] = df.index + 1
        
        # Membuat summary string dari DataFrame untuk dibaca oleh AI
        summary = f"--- DATA GOOGLE TRENDS ({region}) ---\n"
        summary += df.head(5).to_markdown(index=False)
        
        return summary
    except Exception as e:
        return f"Error mengambil data trends: {str(e)}"

def google_search_tool(query):
    """
    Melakukan pencarian di Google Search untuk mendapatkan konteks trend.
    """
    try:
        results = []
        # Mengambil 3 hasil teratas
        for j in search(query, num_results=3, advanced=True):
            results.append(f"- Title: {j.title}\n  Desc: {j.description}\n  URL: {j.url}")
        
        return "\n".join(results)
    except Exception as e:
        return f"Error searching google: {str(e)}"

# --- ADK MULTI-AGENTS ---

# Model Configuration
model_config = "gemini-2.5-flash" # Menggunakan model cepat dan efisien

# 1. Trend Spotter Agent
# Bertugas khusus membaca data mentah dari alat Google Trends
trend_agent = LlmAgent(
    model=model_config,
    name="TrendSpotter",
    description="Agen yang ahli dalam membaca data statistik tren pasar.",
    instruction="""
    Tugas Anda adalah memanggil tool 'get_google_trends_summary'.
    Setelah mendapatkan data, analisislah 3 topik teratas yang paling menarik.
    Jangan mencari informasi tambahan, cukup baca data yang tersedia.
    """,
    tools=[get_google_trends_summary]
)

# 2. Researcher Agent
# Bertugas mencari konteks mendalam tentang topik tertentu
research_agent = LlmAgent(
    model=model_config,
    name="Researcher",
    description="Agen jurnalis yang mencari berita dan fakta terkini via Google Search.",
    instruction="""
    Anda adalah periset andal. Gunakan tool 'google_search_tool' untuk mencari 
    informasi terbaru tentang topik yang diberikan oleh user atau agen lain.
    Berikan rangkuman singkat dan padat berdasarkan hasil pencarian.
    """,
    tools=[google_search_tool]
)

# 3. Root/Coordinator Agent
# Mengatur orkestrasi antar agent
root_agent = LlmAgent(
    model=model_config,
    name="ChiefEditor",
    description="Editor utama yang mengelola tim analis trend dan periset.",
    instruction="""
    Anda adalah Chief Editor. Tugas Anda:
    1. Minta 'TrendSpotter' untuk memberikan data tren terkini di Indonesia.
    2. Pilih SATU tren paling menarik dari laporan TrendSpotter.
    3. Minta 'Researcher' untuk mencari detail berita tentang tren yang dipilih tersebut.
    4. Rangkum semuanya menjadi laporan singkat untuk pengguna.
    
    Gunakan format output:
    # Laporan Tren Terkini
    **Topik:** [Nama Topik]
    **Data:** [Info dari TrendSpotter]
    **Insight Berita:** [Info dari Researcher]
    """,
    sub_agents=[trend_agent, research_agent]
)

