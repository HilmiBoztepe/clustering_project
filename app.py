import time
import io
import requests
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim
from ortools.constraint_solver import routing_enums_pb2, pywrapcp

st.set_page_config(layout="wide", page_title="Lojistik Rota Optimizasyonu")

# ==========================================
# 1. YARDIMCI FONKSİYONLAR (SAAT, GEOCODING, OSRM)
# ==========================================
def time_str_to_min(time_str, base_hour=8):
    """'09:30' formatını mesai başlangıcına (örn. 08:00) göre dakikaya çevirir."""
    try:
        h, m = map(int, str(time_str).strip().split(":"))
        return max(0, (h - base_hour) * 60 + m)
    except Exception:
        return 0

def min_to_time_str(minutes, base_hour=8):
    """Dakikayı tekrar 'HH:MM' saat formatına çevirir."""
    total_min = base_hour * 60 + int(minutes)
    h = (total_min // 60) % 24
    m = total_min % 60
    return f"{h:02d}:{m:02d}"

@st.cache_data(show_spinner=False)
def geocode_address(address):
    """Açık adresi OpenStreetMap (Nominatim) ile (enlem, boylam) koordinatına çevirir."""
    geolocator = Nominatim(user_agent="lojistik_rota_planlayici_2026")
    try:
        location = geolocator.geocode(address, timeout=10)
        if location:
            return round(location.latitude, 6), round(location.longitude, 6), None
        return None, None, "Adres haritada bulunamadı (ilçe ve şehir eklemeyi dene)."
    except Exception as e:
        return None, None, f"Bağlantı hatası: {e}"

@st.cache_data(show_spinner=False)
def get_osrm_matrices(locations):
    """OSRM üzerinden gerçek yol mesafesi (metre) ve süresi (dakika) matrislerini çeker."""
    coords = ";".join([f"{lon},{lat}" for lat, lon in locations])
    url = f"http://router.project-osrm.org/table/v1/driving/{coords}?annotations=distance,duration"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    data = response.json()
    if data.get("code") != "Ok":
        raise ValueError(f"OSRM Hatası: {data.get('message', 'Bilinmeyen hata')}")
    dist_m = [[int(d) if d is not None else 999999 for d in row] for row in data["distances"]]
    time_m = [[int(round(t / 60)) if t is not None else 9999 for t in row] for row in data["durations"]]
    return dist_m, time_m

@st.cache_data(show_spinner=False)
def get_osrm_route_geometry(route_coords):
    """Haritada gerçek sokak çizimi için OSRM rota geometrisini çeker."""
    coords = ";".join([f"{lon},{lat}" for lat, lon in route_coords])
    url = f"http://router.project-osrm.org/route/v1/driving/{coords}?overview=full&geometries=geojson"
    try:
        response = requests.get(url, timeout=10)
        data = response.json()
        if data.get("code") == "Ok":
            return [(lat, lon) for lon, lat in data["routes"][0]["geometry"]["coordinates"]]
    except Exception:
        pass
    return route_coords

# ==========================================
# 2. OR-TOOLS OPTİMİZASYON MOTORU (HETEROJEN FİLO + VRPTW)
# ==========================================
def solve_day_vrptw(depot_loc, day_orders_df, fleet_df, base_hour, max_work_min, service_min):
    locations = [depot_loc] + list(zip(day_orders_df["Enlem"], day_orders_df["Boylam"]))
    demands = [0] + day_orders_df["Yük"].astype(int).tolist()
    service_times = [0] + [service_min] * len(day_orders_df)
    
    time_windows = [(0, max_work_min)]
    for _, row in day_orders_df.iterrows():
        tw_start = time_str_to_min(row["Başlangıç Saati"], base_hour)
        tw_end = time_str_to_min(row["Bitiş Saati"], base_hour)
        if tw_end < tw_start:
            tw_end = max_work_min
        time_windows.append((tw_start, tw_end))

    distance_matrix, time_matrix = get_osrm_matrices(locations)
    vehicle_capacities = fleet_df["Kapasite"].astype(int).tolist()
    num_vehicles = len(vehicle_capacities)

    manager = pywrapcp.RoutingIndexManager(len(locations), num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    # Süre + Müşteri Teslimat Süresi Callback
    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return time_matrix[from_node][to_node] + service_times[from_node]

    transit_cb_idx = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    # Zaman Boyutu
    routing.AddDimension(transit_cb_idx, 60, max_work_min, False, "Time")
    time_dim = routing.GetDimensionOrDie("Time")
    for loc_idx, tw in enumerate(time_windows):
        if loc_idx == 0:
            continue
        index = manager.NodeToIndex(loc_idx)
        time_dim.CumulVar(index).SetRange(tw[0], tw[1])

    # Heterojen Kapasite Boyutu
    def demand_callback(from_index):
        return demands[manager.IndexToNode(from_index)]

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(demand_cb_idx, 0, vehicle_capacities, True, "Capacity")

    # Sığmayan sipariş olursa tüm sistemi çökertmek yerine ceza puanıyla dışarıda bırak
    penalty = 100000
    for node in range(1, len(locations)):
        routing.AddDisjunction([manager.NodeToIndex(node)], penalty)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.seconds = 3

    solution = routing.SolveWithParameters(search_params)
    return {
        "manager": manager,
        "routing": routing,
        "solution": solution,
        "locations": locations,
        "demands": demands,
        "distance_matrix": distance_matrix,
        "time_matrix": time_matrix,
        "day_orders": day_orders_df.reset_index(drop=True)
    }

# ==========================================
# 3. BAŞLANGIÇ VERİLERİ (SESSION STATE)
# ==========================================
if "orders_df" not in st.session_state:
    st.session_state.orders_df = pd.DataFrame([
        {"Müşteri": "Müşteri 1 (Üsküdar)", "Adres": "Üsküdar Meydan, İstanbul", "Enlem": 41.020, "Boylam": 29.010, "Yük": 10, "Teslim Tarihi": "2026-12-18", "Başlangıç Saati": "08:30", "Bitiş Saati": "10:00"},
        {"Müşteri": "Müşteri 2 (Ataşehir)", "Adres": "Ataşehir Bulvarı, İstanbul", "Enlem": 40.980, "Boylam": 29.080, "Yük": 15, "Teslim Tarihi": "2026-12-18", "Başlangıç Saati": "09:00", "Bitiş Saati": "11:00"},
        {"Müşteri": "Müşteri 3 (Ümraniye)", "Adres": "Ümraniye Çarşı, İstanbul", "Enlem": 41.025, "Boylam": 29.090, "Yük": 20, "Teslim Tarihi": "2026-12-18", "Başlangıç Saati": "09:30", "Bitiş Saati": "12:00"},
        {"Müşteri": "Müşteri 4 (Maltepe)", "Adres": "Maltepe Sahil, İstanbul", "Enlem": 40.930, "Boylam": 29.130, "Yük": 12, "Teslim Tarihi": "2026-12-19", "Başlangıç Saati": "09:00", "Bitiş Saati": "11:30"},
        {"Müşteri": "Müşteri 5 (Pendik)", "Adres": "Pendik Marina, İstanbul", "Enlem": 40.880, "Boylam": 29.210, "Yük": 18, "Teslim Tarihi": "2026-12-19", "Başlangıç Saati": "10:00", "Bitiş Saati": "13:00"},
    ])

if "fleet_df" not in st.session_state:
    st.session_state.fleet_df = pd.DataFrame([
        {"Araç Adı": "Araç 1", "Tip": "Panelvan", "Kapasite": 30, "Km Maliyeti (TL)": 6.5},
        {"Araç Adı": "Araç 2", "Tip": "Kamyonet", "Kapasite": 50, "Km Maliyeti (TL)": 9.0},
    ])

if "depot_loc" not in st.session_state:
    st.session_state.depot_loc = (40.990, 29.020)  # Kadıköy

if "opt_results" not in st.session_state:
    st.session_state.opt_results = {}

if "clicked_coords" not in st.session_state:
    st.session_state.clicked_coords = None
    
if "editor_version" not in st.session_state:
    st.session_state.editor_version = 0

if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None

# ==========================================
# 4. ARAYÜZ (3 SEKMELİ YAPI)
# ==========================================
st.title("🚚 Akıllı Teslimat & Rota Optimizasyon Paneli")

tab1, tab2, tab3 = st.tabs([
    "📦 1. Siparişler & Haritadan Ekleme",
    "🚚 2. Filo & Depo Ayarları",
    "🗺️ 3. Rota Optimizasyonu & KPI"
])

# ------------------------------------------
# SEKME 1: SİPARİŞ YÖNETİMİ, EXCEL, GEOCODING, HARİTADAN EKLEME
# ------------------------------------------
with tab1:
    col_up, col_tpl = st.columns([3, 1])
    with col_up:
        uploaded_file = st.file_uploader("Excel (.xlsx) veya CSV dosyası yükle", type=["csv", "xlsx"])
        if uploaded_file is not None:
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.last_uploaded_file != file_id:
                try:
                    new_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
                    required_cols = {"Müşteri", "Adres", "Enlem", "Boylam", "Yük", "Teslim Tarihi", "Başlangıç Saati", "Bitiş Saati"}
                    if required_cols.issubset(set(new_df.columns)):
                        st.session_state.orders_df = new_df[list(required_cols)]
                        st.session_state.last_uploaded_file = file_id
                        st.session_state.editor_version += 1
                        st.success("Dosya başarıyla yüklendi!")
                        st.rerun()
                    else:
                        st.error(f"Eksik sütunlar var. Gerekli sütunlar: {', '.join(required_cols)}")
                except Exception as e:
                    st.error(f"Dosya okunamadı: {e}")

    with col_tpl:
        st.write("")
        st.write("")
        csv_bytes = st.session_state.orders_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("📥 Örnek Şablon (CSV)", data=csv_bytes, file_name="ornek_siparisler.csv", mime="text/csv")

    st.subheader("Canlı Sipariş Tablosu")
    st.caption("Yeni satır ekledikten sonra klavyeden Enter'a basıp dışarı tıkla; ardından aşağıdaki butonları kullan.")
    
    # Dinamik key sayesinde tablo her kod güncellemesinde kendini temizce yeniler
    edited_orders = st.data_editor(
        st.session_state.orders_df,
        num_rows="dynamic",
        use_container_width=True,
        key=f"orders_editor_{st.session_state.editor_version}"
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("📍 Eksik Koordinatları Adresten Bul (Geocoding)", type="secondary"):
            df_temp = edited_orders.copy()
            updated_count = 0
            errors = []

            def is_empty(val):
                return pd.isna(val) or str(val).strip() == "" or val == 0

            with st.spinner("Adresler koordinata çevriliyor..."):
                for idx, row in df_temp.iterrows():
                    adres = str(row["Adres"]).strip() if pd.notna(row["Adres"]) else ""
                    if (is_empty(row["Enlem"]) or is_empty(row["Boylam"])) and adres != "":
                        lat, lon, err = geocode_address(adres)
                        if lat is not None and lon is not None:
                            df_temp.at[idx, "Enlem"] = lat
                            df_temp.at[idx, "Boylam"] = lon
                            updated_count += 1
                        else:
                            errors.append(f"'{adres}': {err}")
                        time.sleep(1)

            if updated_count > 0:
                st.session_state.orders_df = df_temp
                st.session_state.editor_version += 1
                st.rerun()
            elif errors:
                st.warning("Bazı adresler bulunamadı:\n" + "\n".join(errors))
            else:
                st.info("Koordinatı eksik ve adresi dolu bir satır bulunamadı.")

    with c2:
        if st.button("💾 Tablo Değişikliklerini Kaydet"):
            st.session_state.orders_df = edited_orders
            st.session_state.editor_version += 1
            st.success("Sipariş tablosu güncellendi.")
            st.rerun()

    st.divider()
    st.subheader("🗺️ Haritaya Tıklayarak Hızlı Müşteri Ekle")
    col_map, col_form = st.columns([2, 1])

    with col_map:
        m_add = folium.Map(location=st.session_state.depot_loc, zoom_start=11)
        folium.Marker(st.session_state.depot_loc, popup="Depo", icon=folium.Icon(color="black", icon="home")).add_to(m_add)
        for _, r in edited_orders.dropna(subset=["Enlem", "Boylam"]).iterrows():
            folium.Marker([r["Enlem"], r["Boylam"]], popup=str(r["Müşteri"]), icon=folium.Icon(color="blue")).add_to(m_add)

        # Sadece tıklamaları dinle (kaydırma/zoom yaparken sayfayı yenilemez)
        map_click = st_folium(
            m_add,
            height=350,
            use_container_width=True,
            returned_objects=["last_clicked"],
            key="add_point_map"
        )
        if map_click and map_click.get("last_clicked"):
            st.session_state.clicked_coords = (
                round(map_click["last_clicked"]["lat"], 6),
                round(map_click["last_clicked"]["lng"], 6)
            )

    with col_form:
        if st.session_state.clicked_coords:
            st.info(f"Seçilen Nokta: {st.session_state.clicked_coords[0]}, {st.session_state.clicked_coords[1]}")
            with st.form("harita_ekle_form"):
                yeni_ad = st.text_input("Müşteri Adı", value=f"Müşteri {len(edited_orders) + 1}")
                yeni_yuk = st.number_input("Yük (Birim)", min_value=1, max_value=500, value=10)
                yeni_tarih = st.text_input("Teslim Tarihi (YYYY-AA-GG)", value="2026-12-18")
                yeni_bas = st.text_input("Başlangıç Saati", value="09:00")
                yeni_bit = st.text_input("Bitiş Saati", value="12:00")
                if st.form_submit_button("➕ Listeye Ekle", type="primary"):
                    yeni_satir = pd.DataFrame([{
                        "Müşteri": yeni_ad,
                        "Adres": "Haritadan Seçildi",
                        "Enlem": float(st.session_state.clicked_coords[0]),
                        "Boylam": float(st.session_state.clicked_coords[1]),
                        "Yük": int(yeni_yuk),
                        "Teslim Tarihi": yeni_tarih,
                        "Başlangıç Saati": yeni_bas,
                        "Bitiş Saati": yeni_bit
                    }])
                    st.session_state.orders_df = pd.concat([edited_orders, yeni_satir], ignore_index=True)
                    st.session_state.editor_version += 1
                    st.session_state.clicked_coords = None
                    st.rerun()
        else:
            st.write("👈 Yeni müşteri eklemek için soldaki haritada herhangi bir noktaya tıkla.")
# ------------------------------------------
# SEKME 2: FİLO (HETEROJEN) & DEPO AYARLARI
# ------------------------------------------
with tab2:
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.subheader("Depo Konumu")
        depot_addr = st.text_input("Depo Adresi ile Ara", placeholder="Örn: Kadıköy Rıhtım, İstanbul")
        if st.button("Depo Koordinatını Bul"):
            lat, lon, err = geocode_address(depot_addr)
            if lat is not None and lon is not None:
                st.session_state.depot_loc = (lat, lon)
                st.success(f"Depo güncellendi: {lat}, {lon}")
            else:
                st.error(err or "Adres bulunamadı.")
        d_lat = st.number_input("Depo Enlem", value=st.session_state.depot_loc[0], format="%.6f")
        d_lon = st.number_input("Depo Boylam", value=st.session_state.depot_loc[1], format="%.6f")
        st.session_state.depot_loc = (d_lat, d_lon)

    with col_d2:
        st.subheader("Operasyon Saatleri")
        base_hour = st.number_input("Mesai Başlangıç Saati (0-23)", min_value=0, max_value=23, value=8)
        max_work_hours = st.number_input("Maksimum Günlük Çalışma (Saat)", min_value=2, max_value=16, value=10)
        service_min = st.number_input("Müşteri Başına Teslimat Süresi (Dk)", min_value=0, max_value=60, value=5)

    st.divider()
    st.subheader("Heterojen Filo Tablosu")
    st.caption("Farklı kapasite ve yakıt maliyetine sahip araçları buradan ekleyip düzenleyebilirsin.")
    edited_fleet = st.data_editor(st.session_state.fleet_df, num_rows="dynamic", use_container_width=True, key="fleet_editor")
    if st.button("💾 Filo Değişikliklerini Kaydet"):
        st.session_state.fleet_df = edited_fleet
        st.success("Filo güncellendi.")

# ------------------------------------------
# SEKME 3: OPTİMİZASYON, ÇOKLU GÜN & KPI PANELİ
# ------------------------------------------
with tab3:
    if st.button("🚀 Tüm Günler İçin Rotaları Hesapla", type="primary"):
        active_orders = edited_orders.dropna(subset=["Enlem", "Boylam"]).copy()
        active_fleet = edited_fleet.dropna(subset=["Kapasite"]).copy()

        if active_orders.empty or active_fleet.empty:
            st.error("Geçerli koordinatlı en az 1 sipariş ve en az 1 araç olmalı.")
        else:
            st.session_state.opt_results = {}
            dates = sorted(active_orders["Teslim Tarihi"].astype(str).unique())
            with st.spinner("OSRM gerçek yol verileri çekiliyor ve optimizasyon yapılıyor..."):
                for d in dates:
                    day_df = active_orders[active_orders["Teslim Tarihi"].astype(str) == d]
                    try:
                        res = solve_day_vrptw(
                            st.session_state.depot_loc,
                            day_df,
                            active_fleet,
                            base_hour,
                            max_work_hours * 60,
                            service_min
                        )
                        res["fleet_df"] = active_fleet.reset_index(drop=True)
                        res["base_hour"] = base_hour
                        st.session_state.opt_results[d] = res
                    except Exception as e:
                        st.error(f"{d} tarihi hesaplanırken hata oluştu: {e}")

    if st.session_state.opt_results:
        date_keys = list(st.session_state.opt_results.keys())
        date_tabs = st.tabs([f"📅 {d}" for d in date_keys])

        for d_tab, d_key in zip(date_tabs, date_keys):
            with d_tab:
                res = st.session_state.opt_results[d_key]
                solution = res["solution"]
                if not solution:
                    st.error("Bu gün için uygun bir rota bulunamadı.")
                    continue

                manager = res["manager"]
                routing = res["routing"]
                fleet_df = res["fleet_df"]
                day_orders = res["day_orders"]
                time_dim = routing.GetDimensionOrDie("Time")

                # KPI Hesaplamaları
                total_dist_km = 0.0
                total_time_min = 0
                total_cost_tl = 0.0
                total_load_assigned = 0
                active_cap = 0

                vehicle_routes_ui = []
                colors = ["red", "green", "purple", "orange", "darkblue", "cadetblue"]

                m_res = folium.Map(location=res["locations"][0], zoom_start=11)
                folium.Marker(res["locations"][0], popup="Depo", icon=folium.Icon(color="black", icon="home")).add_to(m_res)

                for v_id in range(len(fleet_df)):
                    index = routing.Start(v_id)
                    route_coords = []
                    route_rows = []
                    v_dist_m = 0
                    v_load = 0
                    prev_node = None

                    while not routing.IsEnd(index):
                        node = manager.IndexToNode(index)
                        if prev_node is not None:
                            v_dist_m += res["distance_matrix"][prev_node][node]
                        prev_node = node
                        route_coords.append(res["locations"][node])
                        v_load += res["demands"][node]
                        t_var = time_dim.CumulVar(index)
                        
                        ad = "Depo (Çıkış)" if node == 0 else day_orders.loc[node - 1, "Müşteri"]
                        route_rows.append({
                            "Nokta": ad,
                            "Tahmini Varış": f"{min_to_time_str(solution.Min(t_var), res['base_hour'])} - {min_to_time_str(solution.Max(t_var), res['base_hour'])}",
                            "Yük": v_load
                        })
                        if node != 0:
                            folium.Marker(
                                res["locations"][node],
                                popup=f"{ad} (Yük: {res['demands'][node]})",
                                icon=folium.Icon(color="blue", icon="info-sign")
                            ).add_to(m_res)
                        index = solution.Value(routing.NextVar(index))

                    # Depoya dönüş
                    end_node = manager.IndexToNode(index)
                    if prev_node is not None:
                        v_dist_m += res["distance_matrix"][prev_node][end_node]
                    route_coords.append(res["locations"][end_node])
                    t_var = time_dim.CumulVar(index)
                    route_rows.append({
                        "Nokta": "Depo (Dönüş)",
                        "Tahmini Varış": f"{min_to_time_str(solution.Min(t_var), res['base_hour'])} - {min_to_time_str(solution.Max(t_var), res['base_hour'])}",
                        "Yük": v_load
                    })

                    if len(route_coords) > 2:
                        v_km = v_dist_m / 1000.0
                        v_cost = v_km * float(fleet_df.loc[v_id, "Km Maliyeti (TL)"])
                        v_dur = solution.Min(t_var) - solution.Min(time_dim.CumulVar(routing.Start(v_id)))
                        
                        total_dist_km += v_km
                        total_time_min += v_dur
                        total_cost_tl += v_cost
                        total_load_assigned += v_load
                        active_cap += int(fleet_df.loc[v_id, "Kapasite"])

                        road_geom = get_osrm_route_geometry(route_coords)
                        folium.PolyLine(
                            road_geom,
                            color=colors[v_id % len(colors)],
                            weight=4,
                            opacity=0.85,
                            popup=f"{fleet_df.loc[v_id, 'Araç Adı']} ({v_km:.1f} km)"
                        ).add_to(m_res)

                        vehicle_routes_ui.append((v_id, route_rows, v_km, v_cost, v_load))
                    else:
                        vehicle_routes_ui.append((v_id, None, 0, 0, 0))

                # Atanamayan siparişleri bul
                dropped = []
                for node in range(1, len(res["locations"])):
                    idx = manager.NodeToIndex(node)
                    if solution.Value(routing.NextVar(idx)) == idx:
                        dropped.append(day_orders.loc[node - 1, "Müşteri"])

                # --- KPI KARTLARI ---
                fill_rate = (total_load_assigned / active_cap * 100) if active_cap > 0 else 0
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("📏 Toplam Mesafe", f"{total_dist_km:.1f} km")
                k2.metric("⏱️ Toplam Operasyon Süresi", f"{total_time_min // 60} sa {total_time_min % 60} dk")
                k3.metric("📦 Aktif Filo Doluluk", f"%{fill_rate:.1f}")
                k4.metric("💰 Tahmini Yol Maliyeti", f"{total_cost_tl:,.2f} TL")

                if dropped:
                    st.warning(f"⚠️ Kapasite veya zaman penceresi nedeniyle atanamayan siparişler: {', '.join(dropped)}")

                # --- ARAÇ TABLOLARI ---
                cols = st.columns(len(fleet_df))
                for col, (v_id, rows, v_km, v_cost, v_load) in zip(cols, vehicle_routes_ui):
                    v_name = fleet_df.loc[v_id, "Araç Adı"]
                    v_type = fleet_df.loc[v_id, "Tip"]
                    v_cap = fleet_df.loc[v_id, "Kapasite"]
                    with col:
                        st.markdown(f"**{v_name}** ({v_type} - Kapasite: {v_load}/{v_cap})")
                        if rows:
                            st.caption(f"Mesafe: {v_km:.1f} km | Maliyet: {v_cost:.1f} TL")
                            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                        else:
                            st.info("Bu araca görev atanmadı.")

                # --- SONUÇ HARİTASI (DONMAYI ÖNLEYEN AYARLA) ---
                st.markdown("#### Rota Haritası")
                st_folium(m_res, width=1200, height=500, returned_objects=[], key=f"res_map_{d_key}")