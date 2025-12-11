# MULTIMODAL STOCK PREDICTION

Yunus Emre Özçelik 	       	 221401001  
Ömer Talha Akbulut		 221401005  
Mehmet Ali USLU		 221101043

1. # Proje Açıklaması

   Bu projede S\&P500’den seçtiğimiz AAPL, MSFT, NVDA hisseleri için haber ve sosyal medya metinlerinden duygu (sentiment) çıkarıp teknik göstergelerle birleştirerek ertesi gün fiyat yönünü (yukarı=1 / aşağı=0) tahmin edeceğiz. Metin verileri (haber başlıkları, kısa özetler) NLP ile sayısallaştırılacak; fiyat ve hacimden türeyen RSI, MACD, hareketli ortalamalar, Bollinger bantları gibi özelliklerle birlikte ML modelleri (Logistic Regression, RF/XGBoost…) eğitilecektir. Başarı Accuracy, F1 score ile ölçülecektir.

2. # Kısa Literatür Araştırması

## A. "[Twitter mood predicts the stock market](https://www.sciencedirect.com/science/article/pii/S187775031100007X?via%3Dihub)"

* **Yazarlar:** Bollen, J., Mao, H., & Zeng, X. (2011)  
* **Abstract:** Behavioral economics tells us that emotions can profoundly affect individual behavior and decision-making. Does this also apply to societies at large, i.e. can societies experience mood states that affect their collective decision making? By extension is the public mood correlated or even predictive of economic indicators? Here we investigate whether measurements of collective mood states derived from large-scale Twitter feeds are correlated to the value of the Dow Jones Industrial Average (DJIA) over time. We analyze the text content of daily Twitter feeds by two mood tracking tools, namely OpinionFinder that measures positive vs. negative mood and Google-Profile of Mood States (GPOMS) that measures mood in terms of 6 dimensions (Calm, Alert, Sure, Vital, Kind, and Happy). We cross-validate the resulting mood time series by comparing their ability to detect the public's response to the presidential election and Thanksgiving day in 2008\. A Granger causality analysis and a Self-Organizing Fuzzy Neural Network are then used to investigate the hypothesis that public mood states, as measured by the OpinionFinder and GPOMS mood time series, are predictive of changes in DJIA closing values. Our results indicate that the accuracy of DJIA predictions can be significantly improved by the inclusion of specific public mood dimensions but not others. We find an accuracy of 86.7% in predicting the daily up and down changes in the closing values of the DJIA and a reduction of the Mean Average Percentage Error (MAPE) by more than 6%.

## B. "[Stock Price Prediction Using LSTM,RNN and CNN-Sliding Windows Model](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=8126078)"

* **Yazarlar:** Selvin, S., Vinayakumar, R., Gopalakrishnan, E. A., Menon, V. K., & Soman, K. P. (2017)  
* **Abstract:** Stock market or equity market have a profound impact in today’s economy. A rise or fall in the share price has an important role in determining the investor’s gain. The existing forecasting methods make use of both linear (AR,MA,ARIMA) and non-linear algorithms (ARCH,GARCH,Neural Networks),but they focus on predicting the stock index movement or price forecasting for a single company using the daily closing price. The proposed method is a model independent approach. Here we are not fitting the data to a specific model, rather we are identifying the latent dynamics existing in the data using deep learning architectures. In this work we use three different deep learning architectures for the price prediction of NSE listed companies and compares their performance. We are applying a sliding window approach for predicting future values on a short term basis.The performance of the models were quantified using percentage error.

3. # Veri Kaynağı

   ## A. Finansal Veriler

***Yahoo Finance API (yfinance kütüphanesi)***

* *URL: [https://pypi.org/project/yfinance/](https://pypi.org/project/yfinance/)*  
* *Erişim: Python yfinance kütüphanesi ile ücretsiz API erişimi*  
* *İçerik: AAPL (Apple), MSFT (Microsoft), NVDA (NVIDIA) için günlük fiyat verileri (açılış, kapanış, en yüksek, en düşük, hacim)*  
* *Zaman aralığı: Son 2 yıl (2023-2025)*

***Alpha Vantage API***

* *URL: [https://www.alphavantage.co/](https://www.alphavantage.co/)*  
* *Erişim: Ücretsiz API key ile günlük 500 request*  
* *İçerik: Teknik göstergeler (RSI, MACD, Bollinger Bands) için alternatif kaynak*

  ## B. Sosyal Medya ve Haber Verileri

***Financial News API (NewsAPI)***

* URL: [https://newsapi.org/](https://newsapi.org/)  
* Erişim: Ücretsiz tier ile günlük 100 request  
* İçerik: Apple, Microsoft, NVIDIA ile ilgili finansal haber başlıkları  
* Kaynak: Bloomberg, CNBC, Reuters gibi finans haber siteleri

  ## C. Makroekonomik Veriler

***FRED API (Federal Reserve Economic Data)***

* URL: [https://fred.stlouisfed.org/](https://fred.stlouisfed.org/)  
* İçerik: Faiz oranları, VIX endeksi, S\&P 500 endeks verileri  
* Kullanım: Piyasa genel durumunu yakalamak için


4. # Veri Kümesi Açıklaması

Finansal piyasa analizi ve hisse senedi fiyat yönü tahmini. Projemiz, sosyal medya duygu analizi ile teknik analiz göstergelerini birleştirerek, ABD borsasında işlem gören teknoloji hisselerinin fiyat hareketlerini tahmin etmeyi amaçlamaktadır.

## Hedef Hisse Senetleri

* AAPL (Apple Inc.)  
* MSFT (Microsoft Corporation)  
* NVDA (NVIDIA Corporation)

## Zaman Aralığı ve Boyut

* Zaman Dilimi: 2023-2025 (yaklaşık 2\)  
* Veri Granülaritesi: Günlük bazda  
* Tahmin Edilen Satır Sayısı: Her hisse için \~500-750 gün → Toplam \~1500-2250 satır  
* Haber Verisi: Her hisse için günlük \~10 haber → Toplam \~10.000-15.000 haber

## Veri Sütunları (Features)

A. Finansal Özellikler (Yahoo Finance'den)

* `Date`: Tarih (YYYY-MM-DD formatında)  
* `Open`: Açılış fiyatı ($)  
* `High`: Günlük en yüksek fiyat ($)  
* `Low`: Günlük en düşük fiyat ($)  
* `Close`: Kapanış fiyatı ($)  
* `Volume`: İşlem hacmi (adet)

B. Teknik Göstergeler (Hesaplanacak)

* `RSI_14`: Relative Strength Index (14 günlük)  
* `MACD`: Moving Average Convergence Divergence  
* `MACD_Signal`: MACD sinyal çizgisi  
* `BB_Upper`: Bollinger Bands üst bandı  
* `BB_Lower`: Bollinger Bands alt bandı  
* `MA_7`: 7 günlük hareketli ortalama  
* `MA_30`: 30 günlük hareketli ortalama  
* `Daily_Return`: Günlük getiri oranı (%)

C. Duygu Analizi Özellikleri (Haber Verileri)

* `Sentiment_Score`: Ortalama duygu skoru (-1 ile \+1 arası)  
* `Positive_Ratio`: Pozitif haber oranı (%)  
* `Negative_Ratio`: Negatif haber oranı (%)  
* `Neutral_Ratio`: Nötr haber oranı (%)  
* `News_Count`: Günlük haber sayısı

D. Makroekonomik Özellikler

* `VIX`: Volatilite endeksi  
* `SP500`: S\&P 500 endeks değeri  
* `Interest_Rate`: Federal faiz oranı

E. Hedef Değişken (Target)

* `Price_Direction`: Sonraki günün fiyat hareketi (Binary: 1=Yükseliş, 0=Düşüş)  
  * 1: Eğer `Close(t+1) > Close(t)`  
  * 0: Eğer `Close(t+1) <= Close(t)`

## Veri Yapısı

* Yapılandırılmış Veri: Finansal veriler ve teknik göstergeler  
* Yapılandırılmamış Veri: Haber başlıkları (NLP ile işlenecek)  
* Zaman Serisi: Tarih bazlı sıralı veri

## Tahmini Veri Boyutu

* Finansal Veri: \~5-10 MB (CSV formatında)  
* Metin Verisi: \~500 MB (ham haber metinleri)  
* **İşlenmiş Veri:** \~20-30 MB (feature'lar çıkarıldıktan sonra)

## Veri Kalitesi ve Zorluklar

* **Eksik Veri:** Hafta sonları ve tatil günlerinde borsa kapalı (interpolasyon gerekebilir)  
* **Sınıf Dengesi:** Yükseliş/düşüş günlerinin dengesi kontrol edilecek


5. # Kullanılacak Platform, Araçlar ve Kütüphaneler

   ## Geliştirme Ortamı

* Python 3.8+  
* Jupyter Notebook / Google Colab (ücretsiz GPU için)  
* Git & GitHub (versiyon kontrol)

  ## Veri Toplama

* yfinance: Hisse senedi fiyat verileri  
* requests: NewsAPI erişimi  
* pandas, numpy: Veri işleme

  ## NLP ve Sentiment Analysis

* transformers (HuggingFace): FinBERT, Twitter-roBERTa modelleri  
* nltk, textblob: Temel metin işleme

  ## Makine Öğrenmesi

* scikit-learn: Random Forest, SVM, değerlendirme metrikleri  
* xgboost: Gradient boosting  
* pytorch: LSTM modeli

  ## Teknik Analiz ve Görselleştirme

* ta / pandas\_ta: RSI, MACD, Bollinger Bands  
* matplotlib, seaborn, plotly: Grafikler ve görselleştirme

  ## API Anahtarları

* NewsAPI  
* Alpha Vantage

6. # Proje Aşamaları ve Görev Dağılımı

   ## Hafta 1-4: Veri Toplama ve Ön İşleme

**Yunus Emre:**

* Yahoo Finance'den AAPL, MSFT, NVDA için 2-3 yıllık fiyat verisi toplama  
* Teknik göstergelerin hesaplanması (RSI, MACD, Bollinger Bands, hareketli ortalamalar)  
* Veri temizleme ve eksik değer kontrolü

**Mehmet Ali:**

* NewsAPI ve Finnhub'dan finansal haber başlıklarını çekme  
* Haber verilerinin tarih bazlı organize edilmesi  
* Metin verilerinin ön işlenmesi (temizleme, tokenization)

**Ömer:**

* Veri setlerinin birleştirilmesi ve senkronizasyonu  
* EDA (Exploratory Data Analysis) başlangıcı  
* GitHub repository kurulumu ve proje dokümantasyonu

  ## Hafta 5-8: Duygu Analizi ve Feature Engineering

**Yunus Emre:**

* Teknik göstergelerin optimize edilmesi  
* Lag features oluşturma (önceki günlerin verileri)  
* Feature normalization ve scaling

**Mehmet Ali:**

* BERTurk ile haber sentiment analysis  
* Her haber için duygu skoru hesaplama  
* Günlük sentiment metrikleri oluşturma (pos/neg/neutral ratio)

**Ömer:**

* Detaylı EDA: korelasyon analizi, feature importance  
* Sınıf dengesi kontrolü (yükseliş/düşüş dağılımı)  
* Train/validation/test split

  ## Hafta 9-11: Model Geliştirme ve Eğitim

**Yunus Emre:**

* Random Forest, XGBoost gibi modellerin implementasyonu  
* Hyperparameter optimization  
* Model performans değerlendirmesi


**Mehmet Ali:**

* LSTM modelinin tasarımı ve eğitimi  
* Time series windowing (5-10 günlük pencereler)  
* Pytorch ile model optimizasyonu

**Ömer:**

* Baseline model oluşturma (Logistic Regression)  
* Tüm modellerin sonuçlarının karşılaştırılması  
* Confusion matrix ve metrik hesaplamaları (accuracy, precision, recall, F1)

  ## Hafta 12-14: Analiz, Rapor ve Sunum

**Yunus Emre:**

* Model sonuçlarının detaylı analizi  
* Feature importance görselleştirmeleri  
* Kod optimizasyonu ve temizliği

**Mehmet Ali:**

* IEEE formatında rapor yazımı (giriş, metodoloji, sonuçlar)  
* Grafik ve tablo hazırlığı  
* Literatür taraması ve referanslar

**Ömer:**

* Demo sunumu hazırlığı (PowerPoint/Jupyter Notebook)  
* Final testleri ve hata kontrolü  
* GitHub dokümantasyonu (README, requirements.txt)

  ## Ortak Sorumluluklar

* Haftalık toplantılar ve ilerleme takibi  
* Kod review ve GitHub güncellemeleri  
* Dokümantasyon ve yorum satırları  
* Hata ayıklama ve problem çözme


