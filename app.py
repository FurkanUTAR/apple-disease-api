import cv2
import numpy as np
import pickle
import os
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI(title="Bitki Hastalığı Teşhis API")

# Model dosyasının olup olmadığını kontrol ediyoruz
MODEL_PATH = "yaprak_modeli.pkl"
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as dosya:
        model = pickle.load(dosya)
    print("[SİSTEM] Eğitilmiş model başarıyla yüklendi!")
else:
    model = None
    print("[UYARI] 'yaprak_modeli.pkl' bulunamadı! Lütfen önce egit.py kodunu çalıştırın.")

def tek_resimden_ozellik_cikar(resim_bytes):
    nparr = np.frombuffer(resim_bytes, np.uint8)
    resim = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if resim is None:
        return None

    # Eğitimin aynısı: Standart boyuta getirme
    resim = cv2.resize(resim, (100, 100))

    # 1. Renk Ortalamaları ve Sapmaları
    b_ort, g_ort, r_ort, _ = cv2.mean(resim)
    b_sapma, g_sapma, r_sapma = resim.std(axis=(0, 1))

    # 2. Renk Histogramı
    b_hist = cv2.calcHist([resim], [0], None, [8], [0, 256]).flatten()
    g_hist = cv2.calcHist([resim], [1], None, [8], [0, 256]).flatten()
    r_hist = cv2.calcHist([resim], [2], None, [8], [0, 256]).flatten()

    b_hist /= b_hist.sum()
    g_hist /= g_hist.sum()
    r_hist /= r_hist.sum()

    # 3. Doku ve Kenar Analizi (Sobel)
    gri_resim = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gri_resim, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gri_resim, cv2.CV_64F, 0, 1, ksize=3)
    doku_yogunlugu_x = np.mean(np.abs(sobel_x))
    doku_yogunlugu_y = np.mean(np.abs(sobel_y))

    # Özellikleri tek bir listede topluyoruz
    gorsel_ozellikleri = [
        b_ort, g_ort, r_ort,
        b_sapma, g_sapma, r_sapma,
        doku_yogunlugu_x, doku_yogunlugu_y
    ]
    gorsel_ozellikleri.extend(b_hist)
    gorsel_ozellikleri.extend(g_hist)
    gorsel_ozellikleri.extend(r_hist)

    return np.array([gorsel_ozellikleri])

@app.post("/analiz")
async def analiz_et(file: UploadFile = File(...)):
    if model is None:
        return JSONResponse(status_code=500, content={"hata": "Sunucuda eğitilmiş model dosyası (.pkl) bulunamadı!"})
    
    try:
        resim_icerigi = await file.read()
        ozellik_vektoru = tek_resimden_ozellik_cikar(resim_icerigi)
        
        if ozellik_vektoru is None:
            return JSONResponse(status_code=400, content={"hata": "Geçersiz resim dosyası formatı."})

        # Tahmin ve Güven Oranı Hesaplama
        tahmin_edilen_sinif = model.predict(ozellik_vektoru)[0]
        olasiliklar = model.predict_proba(ozellik_vektoru)
        en_yuksek_olasilik = np.max(olasiliklar) * 100

        return {
            "durum": "basarili",
            "hastalik_adi": str(tahmin_edilen_sinif),
            "dogruluk_orani": f"{en_yuksek_olasilik:.2f}"
        }

    except Exception as e:
        return JSONResponse(status_code=500, content={"hata": f"Sunucu hatası: {str(e)}"})
    
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)