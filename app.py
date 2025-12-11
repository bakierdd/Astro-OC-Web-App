import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import plotly.graph_objects as go
from scipy.optimize import curve_fit
import google.generativeai as genai

st.markdown("""
<style>
    /* Ana Sayfa Stilleri */
    .main { background-color: #0e1117; color: #ffffff; }
    h1 { color: #4db5ff; }
    .stTab { font-size: 1.1rem; font-weight: bold; }
    
    /* --- METRİK KUTULARI İÇİN KESİN ÇÖZÜM --- */
    
    /* Metrik Değerlerinin Fontunu Biraz Daha Küçültme */
    div[data-testid="stMetricValue"] {
        font-size: 1.05rem !important; /* Bir tık daha küçük font */
        font-weight: bold;
    }
    
    /* Metrik Başlıklarını (Düzeltme (dP)) biraz büyütme */
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
    }
    
    /* Metrik Kutusunun İçeriğinin Sığması İçin Genişliği Artırma */
    div[data-testid="stMetric"] {
        /* Tüm metrik kutuları için minimum genişlik zorunlu kılınır */
        min-width: 140px !important; 
        padding: 5px 5px !important;
        margin-bottom: 0px !important;
    }
    
    /* Özellikle sayıların kesildiği '...' sorununu çözer */
    div[data-testid="stMetricValue"] {
        white-space: nowrap; /* Sayının tek satırda kalmasını sağlar */
        overflow: visible; /* Taşmaya izin verir (gerekirse) */
        min-width: 120px; /* Sadece sayının tutulduğu alanın genişliği */
    }
</style>
""", unsafe_allow_html=True)

# --- AYARLAR ---
import streamlit as st
# ... diğer importlar ...

#  Anahtarı Streamlit'in gizli (secrets) depolama alanından oku.
MY_API_KEY = st.secrets["AIzaSyARlKDjELdKMvk0IjNG_U3NTNRUjmcB68I"]


# AI Kurulumu
try:
    genai.configure(api_key=MY_API_KEY)
    model = genai.GenerativeModel('gemini-flash-latest') 
    AI_AVAILABLE = True
except Exception as e:
    AI_AVAILABLE = False

# --- YARDIMCI GÖRSELLEŞTİRME FONKSİYONLARI ---
def custom_formatter(number, decimal_places_default, use_full_mode):
    if number is None or abs(number) == np.inf:
        return "-"
    if use_full_mode and abs(number) != 0 and abs(number) < 1e-6:
        return f"{number:.15f}".rstrip('0')
    elif number == 0:
        return "0.0"
    else:
        return f"{number:.{decimal_places_default}f}"

# --- MATEMATİK MOTORU (Sadece ilgili kısımlar) ---

def parse_data(uploaded_file):
    df = None
    try:
        if uploaded_file.name.endswith('.xlsx'):
            df = pd.read_excel(uploaded_file)
        else:
            separators = [r'\s+', ',', ';']
            for sep in separators:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, sep=sep, header=None, engine='python')
                    if df is not None and not df.empty and df.shape[1] >= 1:
                        break
                except: continue
        if df is None or df.empty: return None
        first_col = df.columns[0]
        df = df.rename(columns={first_col: 'O'})
        if df['O'].dtype == object:
            df['O'] = df['O'].astype(str).str.replace(',', '.')
        df['O'] = pd.to_numeric(df['O'], errors='coerce')
        df = df.dropna(subset=['O'])
        if df.empty: return None
        return df
    except: return None

def analyze_epochs(df, t0_ref, p_ref):
    df['E_raw'] = (df['O'] - t0_ref) / p_ref
    df['E_prime'] = np.round(df['E_raw'])
    df['C_linear_ref'] = t0_ref + (df['E_prime'] * p_ref)
    df['O-C'] = df['O'] - df['C_linear_ref']
    return df

def correct_trend(df, use_quadratic=False):
    try:
        X = pd.DataFrame({'const': 1, 'E': df['E_prime']})
        if use_quadratic:
            X['E2'] = df['E_prime']**2
        y = df['O-C']
        model_ols = sm.OLS(y, X).fit()
        params = model_ols.params
        results = {
            'dt0': params.get('const', 0),
            'dp': params.get('E', 0),
            'qc': params.get('E2', 0),
            'residuals': model_ols.resid,
            'model_y': model_ols.predict(X)
        }
        return results
    except:
        return {'dt0':0, 'dp':0, 'qc':0, 'residuals': np.zeros(len(df)), 'model_y': np.zeros(len(df))}

def solve_kepler_vectorized(M, e):
    E = M.copy()
    for _ in range(50):
        next_E = M + e * np.sin(E)
        if np.all(np.abs(next_E - E) < 1e-8): return next_E
        E = next_E
    return E

def lite_func_detailed(epochs, p3, t03, e3, w3, asin3, p_val):
    p3_days = p3 * 365.25
    w3_rad = np.deg2rad(w3)
    t = epochs * p_val
    M_rad = (2 * np.pi * (t - t03) / p3_days) % (2 * np.pi)
    E_rad = solve_kepler_vectorized(M_rad, e3)
    v_rad = 2 * np.arctan(np.sqrt((1 + e3) / (1 - e3)) * np.tan(E_rad / 2))
    term1 = (1 - e3**2) / (1 + e3 * np.cos(v_rad))
    term2 = np.sin(v_rad + w3_rad)
    tau = asin3 * term1 * term2
    return tau, v_rad, M_rad

def lite_func_fit(epochs, p3, t03, e3, w3, asin3, p_val):
    tau, _, _ = lite_func_detailed(epochs, p3, t03, e3, w3, asin3, p_val)
    return tau

def calc_detailed_lite(df, params, p_val):
    tau, v_rad, M_rad = lite_func_detailed(
        df['E_prime'].values, 
        params['p3'], params['t03'], params['e3'], params['w3'], params['asin3'], 
        p_val
    )
    df['LITE_Model'] = tau
    df['Final_Residuals'] = df['Trend_Residuals'] - tau
    df['True_Anomaly_Deg'] = np.degrees(v_rad)
    df['Mean_Anomaly_Deg'] = np.degrees(M_rad)
    # Bu isimler Dataframe'in asıl sütun isimleridir:
    df['Trendsiz O-C'] = df['Trend_Residuals']
    df['v (Gerçel Ayrılık °)'] = df['True_Anomaly_Deg']
    df['τ (Gecikme - Gün)'] = df['LITE_Model']
    return df


# --- SESSION STATE (Aynı kalır) ---
if 'analyzed' not in st.session_state: st.session_state['analyzed'] = False
if 'df_result' not in st.session_state: st.session_state['df_result'] = None
if 'trend_params' not in st.session_state: st.session_state['trend_params'] = {}
if 'lite_params' not in st.session_state:
    st.session_state['lite_params'] = {'p3': 10.0, 'asin3': 0.01, 'e3': 0.0, 'w3': 90.0, 't03': 0.0}

# --- ARAYÜZ ---
st.title("🔭 AI Destekli O-C Analiz İstasyonu")
st.markdown("---")

# --- SOL PANEL ---
with st.sidebar:
    st.header("1. Veri ve Ayarlar")
    
    if MY_API_KEY == "BURAYA_KENDI_API_ANAHTARINI_YAPIŞTIR":
        st.warning("⚠️ Lütfen kodun içine API Key'inizi yapıştırın!")
    
    uploaded_file = st.file_uploader("Veri Dosyası (.dat, .txt)", type=["txt", "dat", "csv", "xlsx"])
    
    st.subheader("Sistem Parametreleri")
    t0_val = st.number_input("T0 (Başlangıç)", value=54954.735, format="%.4f")
    p_val = st.number_input("P (Periyot)", value=1.25038, format="%.6f")
    
    st.markdown("---")
    use_quad = st.checkbox("Parabolik Terim (Kütle Aktarımı)", value=False)
    
    st.subheader("3. Görselleştirme Ayarları")
    show_full_decimal_display = st.checkbox("Tam Decimal Gösterimi (e-notation'sız)", value=False, help="Çok küçük sayıları tam ondalık basamaklarıyla gösterir.")
    st.session_state['show_full_decimal'] = show_full_decimal_display
    
    if st.button("ANALİZİ BAŞLAT 🚀", type="primary", use_container_width=True):
        if uploaded_file:
            raw_df = parse_data(uploaded_file)
            if raw_df is not None:
                df = analyze_epochs(raw_df, t0_val, p_val)
                res = correct_trend(df, use_quadratic=use_quad)
                
                df['Trend_Model'] = res['model_y']
                df['Trend_Residuals'] = res['residuals']
                
                st.session_state['df_result'] = df
                st.session_state['trend_params'] = res
                st.session_state['analyzed'] = True
                st.session_state['lite_params']['t03'] = 0.0
            else: st.error("Dosya formatı hatalı.")
        else: st.warning("Lütfen dosya yükleyin.")

# --- ANA EKRAN ---
if st.session_state['analyzed'] and st.session_state['df_result'] is not None:
    
    df = st.session_state['df_result']
    tp = st.session_state['trend_params']
    use_full_mode = st.session_state.get('show_full_decimal', False)
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 1. Trend Analizi", 
        "🌌 2. LITE (3. Cisim)", 
        "🤖 3. AI Raporu",
        "📐 4. Detaylı Hesaplamalar (v, τ, c)"
    ])
    
    # --- TAB 1: TREND ANALİZİ ---
    with tab1:
        col1, col2 = st.columns([3, 1])
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['E_prime'], y=df['O-C'], mode='markers', name='Gözlem', marker=dict(color='#4db5ff', size=8)))
            fig.add_trace(go.Scatter(x=df['E_prime'], y=tp['model_y'], mode='lines', name='Trend Fit', line=dict(color='red', dash='dash', width=2)))
            fig.update_layout(title="O-C Diyagramı ve Trend", xaxis_title="Epok (E)", yaxis_title="O-C (Gün)", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            
        with col2:
            st.markdown("### 🧮 Hesaplama Özeti")
            st.divider()
            
            # --- PERİYOT VE T0 ANALİZİ ---
            dp = tp['dp']
            st.metric("Düzeltme (dP)", custom_formatter(dp, 9, use_full_mode))
            
            if dp < 0: 
                st.success(f"🐢 **UZUN PERİYOT**")
                st.caption("✅ Gerçek periyot, referans değerden daha büyüktür.")
            elif dp > 0: 
                st.warning(f"🐇 **KISA PERİYOT**")
                st.caption("✅ Gerçek periyot, referans değerden daha küçüktür.")
            else:
                st.info("Tam Beklenen")
            p_durum_text = "UZUN (Yavaşlıyor)" if dp < 0 else "KISA (Hızlanıyor)" 

            st.divider()

            dt0 = tp['dt0']
            st.metric("Düzeltme (dT0)", custom_formatter(dt0, 5, use_full_mode))
            t0_durum_text = "GECİKMELİ (Pozitif Kayma)" if dt0 > 0 else "ERKEN (Negatif Kayma)"
            
            if dt0 > 0: st.write(f"🕒 T0 **GEÇ** kalmıştır.")
            else: st.write(f"🕒 T0 **ERKEN** gelmiştir.")

            # --- PARABOLİK ANALİZ ---
            if use_quad:
                st.divider()
                qc = tp['qc']
                st.metric("Q Katsayısı", custom_formatter(qc, 3, use_full_mode))
                if qc > 0: 
                    st.error("📈 **DEĞİŞİM: P Artıyor.**")
                    st.caption("⚠️ Periyot, zamanla artış göstermektedir.")
                else: 
                    st.error("📉 **DEĞİŞİM: P Azalıyor.**")
                    st.caption("⚠️ Periyot, zamanla azalma göstermektedir.")

   # --- TAB 2: LITE ANALİZİ ---
    with tab2:
        # Önemli kontrol: df ve trend sonuçları mevcut mu?
        if st.session_state['df_result'] is None:
            st.error("Lütfen önce 'ANALİZİ BAŞLAT' butonuna basarak trend analizini tamamlayın.")
            df = pd.DataFrame({'E_prime': [0], 'Trend_Residuals': [0]}) # Hata vermemesi için boş DataFrame

        col_g, col_c = st.columns([3, 1])
        with col_c:
            st.markdown("#### Yörünge Ayarları")
            
            # OTOMATİK FİT BUTONU
            if st.button("✨ OTOMATİK FİT YAP", use_container_width=True):
                try:
                    # Başlangıç değerlerini session state'ten al
                    p0 = [st.session_state.lite_params[k] for k in ['p3','t03','e3','w3','asin3']]
                    
                    # p_val, dışarıdan alınan ana periyot değeri
                    fit_func = lambda x, p3, t03, e3, w3, asin3: lite_func_fit(x, p3, t03, e3, w3, asin3, p_val)
                    
                    with st.spinner("LITE optimizasyonu yapılıyor..."):
                        popt, pcov = curve_fit(
                            fit_func, 
                            df['E_prime'].values, 
                            df['Trend_Residuals'].values, 
                            p0=p0, 
                            # Bounds: P3(0.1-200 yıl), T03(Geniş), e3(0-0.99), w3(0-360), asin3(0-0.5 gün)
                            bounds=([0.1, -1e5, 0, 0, 0], [200, 1e5, 0.99, 360, 0.5]), 
                            maxfev=10000 # Maksimum deneme sayısı artırıldı
                        )
                        
                    keys = ['p3','t03','e3','w3','asin3']
                    for i, k in enumerate(keys): st.session_state.lite_params[k] = popt[i]
                    st.success("Fit Tamamlandı!")
                except Exception as e: 
                    # Hata mesajını daha anlaşılır yapalım
                    st.error(f"Fit Başarısız oldu. Hata: {e}")
                    st.warning("Lütfen manuel olarak P3 ve Genlik değerlerini (Tablo 4'teki sinüzoidal genliğe yakın) girip tekrar deneyin.")

            st.divider()
            # Manuel Ayarlar (Aynı kalır)
            def up(k): st.session_state.lite_params[k] = st.session_state[f"i_{k}"]
            st.number_input("P3 (Yıl)", key="i_p3", value=float(st.session_state.lite_params['p3']), step=0.1, on_change=up, args=('p3',))
            st.number_input("Genlik (Gün)", key="i_asin3", value=float(st.session_state.lite_params['asin3']), step=0.001, format="%.5f", on_change=up, args=('asin3',))
            st.number_input("e3 (Dış Merkezlik)", key="i_e3", value=float(st.session_state.lite_params['e3']), step=0.01, max_value=0.99, on_change=up, args=('e3',))
            st.number_input("w3 (Enberi Açısı)", key="i_w3", value=float(st.session_state.lite_params['w3']), step=10.0, on_change=up, args=('w3',))
            st.number_input("T03 Kaydırma", key="i_t03", value=float(st.session_state.lite_params['t03']), step=100.0, on_change=up, args=('t03',))


        with col_g:
            # Grafik çizim kısmı aynı kalır
            lp = st.session_state.lite_params
            df = calc_detailed_lite(df, lp, p_val)
            smooth_E = np.linspace(df['E_prime'].min(), df['E_prime'].max(), 500)
            smooth_y = lite_func_fit(smooth_E, lp['p3'], lp['t03'], lp['e3'], lp['w3'], lp['asin3'], p_val)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df['E_prime'], y=df['Trend_Residuals'], mode='markers', name='Veri', marker=dict(color='#00cc96', size=8)))
            fig.add_trace(go.Scatter(x=smooth_E, y=smooth_y, mode='lines', name='3. Cisim Modeli', line=dict(color='white', width=3)))
            fm = (173.15 * lp['asin3'])**3 / (lp['p3']**2) if lp['p3'] > 0 else 0
            fig.add_annotation(text=f"e: {lp['e3']:.3f}, w: {lp['w3']:.1f}°", xref="paper", yref="paper", x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.7)")
            fig.update_layout(title="3. Cisim Yörünge Modeli", template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
    # --- TAB 3: AI RAPORU --- (Aynı kalır)
    with tab3:
        st.header("🤖 Yapay Zeka Astrofizik Raporu")
        st.markdown(", hesaplanan matematiksel veriler ve grafik şekli yorumlanıyor.")
        
        dp = tp['dp']
        dt0 = tp['dt0']
        p_durum_text = "UZUN (Yavaşlıyor)" if dp < 0 else "KISA (Hızlanıyor)" 
        t0_durum_text = "GECİKMELİ (Pozitif Kayma)" if dt0 > 0 else "ERKEN (Negatif Kayma)"
        
        lp = st.session_state.lite_params
        fm_val = (173.15 * lp['asin3'])**3 / (lp['p3']**2) if lp['p3'] > 0 else 0
        
        col_ai1, col_ai2 = st.columns([1, 2])
        
        with col_ai1:
            st.markdown("### 📊 Analiz Verileri")
            st.write(f"- **Periyot Durumu:** `{p_durum_text}`")
            st.write(f"- **Zamanlama (T0):** `{t0_durum_text}`")
            st.divider()
            st.write(f"- **LITE Periyodu:** `{lp['p3']:.2f}` yıl")
            st.write(f"- **Kütle Fonksiyonu:** `{custom_formatter(fm_val, 8, use_full_mode)}` M☉")
            
            if st.button("🧠 YORUMLA ", type="primary"):
                if not AI_AVAILABLE: st.error("API Anahtarı girilmemiş veya kütüphane eksik!")
                else:
                    with st.spinner("gökbilimci verileri inceliyor..."):
                        try:
                            # ... Prompt logic ...
                            prompt = f"""
                            Sen uzman bir astrofizikçisin. Aşağıdaki Örten Çift Yıldız analiz sonuçlarını yorumla.
                            
                            BULGULAR:
                            1. TREND ANALİZİ: Sistemin gerçek periyodu referans değerden {p_durum_text}.
                            2. 3. CİSİM ANALİZİ (LiTE): {lp['p3']:.2f} yıllık periyodik değişim bulundu.
                            3. Kütle Fonksiyonu f(m): {fm_val:.8f} Güneş Kütlesi.
                            
                            GÖREVİN:
                            - f(m) değerine göre 3. cismin türünü (Gezegen/Yıldız) belirle.
                            - Bu sistemin önemi nedir?
                            
                            Cevabı bilimsel, net ve maddeler halinde Türkçe yaz.
                            """
                            response = model.generate_content(prompt)
                            st.session_state['ai_response'] = response.text
                        except Exception as e:
                            st.error(f"AI Hatası: {e}")

        with col_ai2:
            if 'ai_response' in st.session_state:
                st.success("✅ Rapor Hazırlandı")
                st.markdown(st.session_state['ai_response'])
            else:
                st.info("Sol taraftaki 'YORUMLA' butonuna basarak yapay zeka görüşünü alabilirsiniz.")

    # --- TAB 4: DETAYLI HESAPLAMALAR (Son Kontrol Edilen Kod) ---
    with tab4:
        st.header("📐 Fiziksel Parametreler ve Hesap Detayları")
        lp = st.session_state.lite_params
        use_full_mode = st.session_state.get('show_full_decimal', False)

        # 1. SABİTLER TABLOSU (Format ve Metrikler Fix'i)
        c1, c2, c3, c4, c5 = st.columns(5)
        c_val = tp['qc'] if use_quad else 0.0
        fm_v = (173.15 * lp['asin3'])**3 / (lp['p3']**2) if lp['p3'] > 0 else 0

        c1.metric("w (Omega)", f"{lp['w3']:.1f}°", help="Enberi Boylamı")
        c2.metric("a*sin(i)", f"{lp['asin3']:.5f} gün", help="Yörünge Yarıçapı İzdüşümü")
        c3.metric("e (Dış Merkezlik)", f"{lp['e3']:.3f}", help="Eccentricity")

        c_display = custom_formatter(c_val, 10, use_full_mode) 
        fm_display = custom_formatter(fm_v, 13, use_full_mode) 
        
        c4.metric("c (Katsayı)", c_display, help="Trend Analizindeki Parabolik Katsayı (Q)")
        c5.metric("f(m)", f"{fm_display} M☉")

        st.divider()
        
        # 2. GRAFİKLER (Aynı kalır)
        col_graf1, col_graf2 = st.columns(2)
        with col_graf1:
            st.subheader("Gerçel Ayrıklık (v) Değişimi")
            smooth_E_v = np.linspace(df['E_prime'].min(), df['E_prime'].max(), 500)
            _, v_smooth, _ = lite_func_detailed(smooth_E_v, lp['p3'], lp['t03'], lp['e3'], lp['w3'], lp['asin3'], p_val)
            v_deg_smooth = np.degrees(v_smooth) 
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(x=smooth_E_v, y=v_deg_smooth, mode='lines', name='v (True Anomaly)', line=dict(color='orange')))
            fig_v.update_layout(title="Gerçel Ayrıklık (v) vs Epok", xaxis_title="Epok (E)", yaxis_title="v (Derece)", template="plotly_dark")
            st.plotly_chart(fig_v, use_container_width=True)
            
        with col_graf2:
            st.subheader("Gecikme Süresi (τ) Katkısı")
            fig_tau = go.Figure()
            fig_tau.add_trace(go.Scatter(x=df['E_prime'], y=df['LITE_Model'], mode='lines', name='τ (Tau)', line=dict(color='cyan')))
            fig_tau.update_layout(title="Gecikme (τ) vs Epok", xaxis_title="Epok (E)", yaxis_title="τ (Gün)", template="plotly_dark")
            st.plotly_chart(fig_tau, use_container_width=True)

        st.divider()
        
        # 3. DETAYLI VERİ TABLOSU (KeyError Fix'i)
        st.subheader("🗂️ Hesaplama Dökümü (Veri Tablosu)")
        
        # Sütunları doğru isimlerle seçiyoruz
        detail_df = df[['E_prime', 'O', 'O-C', 'Trend_Residuals', 'True_Anomaly_Deg', 'LITE_Model']].copy()
        
        # Sütun isimlerini Türkçe olarak yeniden atıyoruz (KeyError fix'i)
        detail_df.columns = ['Epok (E)', 'Gözlem (O)', 'Ham O-C', 'Trendsiz O-C', 'v (Gerçel Ayrıklık °)', 'τ (Gecikme - Gün)']
        
        st.dataframe(detail_df, use_container_width=True, height=400)
        
        csv = detail_df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Bu Tabloyu İndir (CSV)", data=csv, file_name="detayli_hesaplamalar.csv", mime="text/csv")

elif not st.session_state['analyzed']:
    st.info("👈 Analizi başlatmak için sol menüden dosya yükleyin ve T0 ve P değerlerini girin.")

# --- KOD SONU ---
