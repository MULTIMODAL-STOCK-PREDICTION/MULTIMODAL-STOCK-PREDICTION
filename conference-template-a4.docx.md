Çok Modlu Hisse Senedi Fiyat Tahmini: Finansal Haberlerin ve Teknik Analizin Entegrasyonu

Mehmet Ali Uslu  
*Bilgisayar Mühendisliği (3. Sınıf)*   
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
Ankara, Türkiye  
mehmetaliuslu28@gmail.com

Ömer Talha Akbulut  
*Yapay Zeka Mühendisliği (3. sınıf)*  
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
*Ankara, Türkiye*  
oakbulut@etu.edu.tr

Yunus Emre Özçelik  
*Yapay Zeka Mühendisliği (3. sınıf)*  
*TOBB Ekonomi ve Teknoloji Üniversitesi*  
*Ankara, Türkiye*  
yesozcelik@etu.edu.tr

***Abstract*****— Finansal piyasaların son derece değişken, kaotik ve gürültülü yapısı (stochastic nature), hisse senedi fiyat hareketlerinin tahmin edilmesini yapay zeka ve makine öğrenmesi alanındaki en zorlu problemlerden biri haline getirmektedir. Geleneksel yaklaşımlar genellikle ya sadece geçmiş fiyat verilerine odaklanan teknik analiz yöntemlerini ya da şirket bilançolarına odaklanan temel analiz yöntemlerini kullanmaktadır. Ancak, Davranışsal Finans teorilerinin de öne sürdüğü üzere, yatırımcı psikolojisi ve piyasaya düşen anlık haber akışları, fiyat oluşumlarında belirleyici bir role sahiptir. Bu bağlamda, bu çalışmanın temel amacı, hisse senedi fiyatlarının yönünü (Artış/Azalış) tahmin etmek için sayısal (nicel) veriler ile metinsel (nitel) verileri birleştiren, çok modlu (multi-modal) ve hibrit bir makine öğrenmesi hattı (pipeline) geliştirmektir.

Proje kapsamında, S&P 500 endeksinde yer alan ve piyasa değeri açısından dünyanın en büyük teknoloji şirketlerinden olan Apple (AAPL), Microsoft (MSFT) ve Nvidia (NVDA) hisse senetleri vaka çalışması olarak seçilmiştir. Veri seti oluşturma aşamasında, Yahoo Finance API aracılığıyla bu hisselere ait günlük Açılış (Open), Yüksek (High), Düşük (Low), Kapanış (Close) ve Hacim (Volume) verileri 2022-2023 yılları arasını kapsayacak şekilde çekilmiştir. Buna ek olarak, finansal piyasalar üzerindeki duygu durumunu analiz edebilmek amacıyla Hugging Face kütüphanesinden temin edilen "FNSPID-filtered-nasdaq-100" veri seti kullanılmıştır. Bu haber metinleri, finansal metinler üzerinde önceden eğitilmiş (pre-trained) ve literatürde yüksek başarı gösteren **FinBERT** (Financial BERT) modeli kullanılarak işlenmiş; her bir haber başlığı için "Pozitif", "Negatif" ve "Nötr" olasılık skorları üretilerek sayısal özniteliklere dönüştürülmüştür. Bu sayede, teknik indikatörlerin (RSI, MACD, Bollinger Bantları vb.) sağladığı matematiksel sinyaller ile haberlerin yarattığı psikolojik etki aynı düzlemde birleştirilmiştir.

Oluşturulan bu kapsamlı veri seti üzerinde, Lojistik Regresyon (Baseline), Random Forest, Gradient Boosting, XGBoost ve Uzun Kısa Süreli Bellek (LSTM) olmak üzere beş farklı makine öğrenmesi algoritması eğitilmiş ve performansları karşılaştırmalı olarak analiz edilmiştir. Deneysel sonuçlar incelendiğinde, topluluk öğrenmesi (ensemble learning) tabanlı **Random Forest** modelinin, test veri setinde **%53.37 Doğruluk (Accuracy)** ve **%62.18 F1-Score** değeri ile en dengeli ve başarılı performansı sergilediği görülmüştür. Buna karşın, zaman serisi problemlerinde sıkça tercih edilen derin öğrenme mimarisi **LSTM** ve güçlü bir gradyan artırma algoritması olan **XGBoost**, bu veri setinde %50 civarında bir doğruluk elde ederek, rastgele tahmin (random guess) seviyesini anlamlı ölçüde geçememiştir. Özellikle Lojistik Regresyon modelinin %100 "Recall" değerine sahip olması, modelin neredeyse tüm örnekleri "Artış" olarak tahmin etme eğiliminde olduğunu (Over-prediction of majority class) ve ayırt ediciliğinin düşük olduğunu ortaya koymuştur. Bu sonuçlar, finansal zaman serilerinin içerdiği yüksek gürültü oranının (noise-to-signal ratio) ve veri seti boyutunun sınırlı olmasının, karmaşık derin öğrenme modellerinin başarısını kısıtladığını; buna karşın Random Forest gibi varyansı düşüren yöntemlerin bu tür problemlerde daha dirençli (robust) olduğunu göstermektedir. Çalışma, çok modlu veri analitiğinin potansiyelini ortaya koyarken, hisse senedi tahmininde salt algoritma karmaşıklığının başarı için yeterli olmadığını, veri kalitesinin ve öznitelik mühendisliğinin kritik önem taşıdığını vurgulamaktadır.**

***Anahtar Kelimeler: Hisse Senedi Tahmini (Stock Prediction), Çok Modlu Öğrenme (Multi-modal Learning), FinBERT, Duygu Analizi (Sentiment Analysis), Random Forest, LSTM, Doğal Dil İşleme (NLP), Yapay Zeka.***

1. # Giriş – Problem Tanımı

Finansal piyasalar, küresel ekonominin can damarı olmasının yanı sıra, milyonlarca bireysel ve kurumsal yatırımcının, hedge fonlarının ve otonom algoritmaların etkileşime girdiği dinamik, karmaşık ve kaotik bir yapıya sahiptir. Hisse senedi fiyatları, sadece şirketlerin finansal performansları veya makroekonomik verilerle değil; jeopolitik gelişmeler, düzenleyici kurum kararları, teknolojik inovasyonlar ve en önemlisi "yatırımcı psikolojisi" ile doğrudan şekillenmektedir. Yüzyıllardır iktisatçılar ve matematikçiler, piyasa hareketlerini önceden tahmin edebilmek adına çeşitli modeller geliştirmişlerdir.

Bu modellerin en temelinde, 1970'lerde Eugene Fama tarafından geliştirilen "Etkin Piyasa Hipotezi" (Efficient Market Hypothesis - EMH) yatar. EMH'nin "Yarı Güçlü Formu"na göre, halka açık tüm bilgiler (finansal tablolar, haberler, geçmiş fiyatlar) zaten anlık olarak hisse fiyatına yansımıştır. Bu teoriye göre, piyasayı sürekli olarak "yenmek" ve ortalamanın üzerinde getiri sağlamak imkansızdır; çünkü fiyatlar yeni bir bilgi geldiğinde anında (instantaneously) yeni denge noktasına ulaşır. Eğer piyasalar tam anlamıyla etkin olsaydı, fiyat hareketleri tahmin edilemez bir "Rastgele Yürüyüş" (Random Walk) izlerdi.

Ancak, modern finans dünyasında ve Davranışsal Finans (Behavioral Finance) literatüründe EMH'nin varsayımlarının gerçek hayatta her zaman geçerli olmadığı kanıtlanmıştır. Piyasa katılımcıları her zaman rasyonel değildir; korku (Panic Selling), açgözlülük (FOMO), sürü psikolojisi (Herding) ve aşırı güven gibi bilişsel önyargılar, fiyatların "adil değer"den (fair value) sapmasına ve anomalilerin oluşmasına neden olur. Özellikle 21. yüzyılda, sosyal medyanın (Twitter/X, Reddit) ve dijital haberleşmenin hız kazanmasıyla birlikte, "bilgi"nin yayılma hızı ve bu bilginin yatırımcılar üzerindeki duygusal etkisi, piyasa volatilitesinin ana kaynağı haline gelmiştir. Bir şirketin CEO'sunun attığı tek bir tweet veya bir skandal haberi, şirketin temel göstergeleri (bilançosu) değişmese bile, hisse fiyatında dakikalar içinde %5-10'luk dalgalanmalara yol açabilmektedir.

Geleneksel piyasa analizi yöntemleri iki ana başlıkta toplanır:
1.  **Temel Analiz (Fundamental Analysis):** Şirketin gelir tablolarını, nakit akışını ve sektörel konumunu inceler. Uzun vadeli değer yatırımı için uygundur ancak kısa vadeli fiyat dalgalanmalarını açıklamakta yetersiz kalır.
2.  **Teknik Analiz (Technical Analysis):** Geçmiş fiyat ve hacim verilerine bakarak grafik formasyonları ve matematiksel indikatörler (RSI, MACD, Hareketli Ortalamalar) kullanır. "Tarih tekerrürden ibarettir" varsayımına dayanır. Ancak bu yöntem, fiyatı hareket ettiren "neden"i (causality) sorgulamaz; sadece "sonuç" olan fiyat hareketine bakar. Örneğin, bir hisse teknik olarak "aşırı alım" (Overbought) bölgesinde olsa bile, çok olumlu bir haber akışıyla yükselmeye devam edebilir.

Bu bağlamda, günümüzün modern yatırım stratejilerinde, hem nicel (sayısal/teknik) verileri hem de nitel (metinsel/haber) verileri aynı anda işleyebilen **"Çok Modlu" (Multi-Modal)** yapay zeka sistemlerine duyulan ihtiyaç artmıştır. Bu proje, sadece geçmiş fiyatlara bakan "kör" bir teknik analiz modeli yerine, o fiyat hareketine neden olan haber akışını ve piyasa duyusunu (sentiment) da "okuyabilen" hibrit bir model geliştirmeyi amaçlamaktadır.

Proje kapsamında **"Hisse Senedi Yön Tahmini" (Stock Movement Prediction)** problemi, denetimli bir sınıflandırma (Supervised Classification) problemi olarak ele alınmıştır. S&P 500 endeksinin lokomotifi konumundaki teknoloji devleri (Apple, Microsoft, Nvidia) üzerinde, bir sonraki seans gününde hisse fiyatının "Yükseleceği" veya "Düşeceği" tahmin edilmeye çalışılmıştır. Bu kapsamda şu kritik araştırma sorularına (Research Questions) yanıt aranmıştır:

1.  **Haberlerin Tahmin Gücü:** Finansal haber metinlerinden Doğal Dil İşleme (NLP) yöntemleriyle, özellikle alana özgü eğitilmiş **FinBERT** modeliyle çıkarılan duygu skorları, hisse senedi yön tahmininde istatistiksel olarak anlamlı bir bilgi kazancı (Information Gain) sağlamakta mıdır?
2.  **Model Mimarisi Karşılaştırması:** Sınırlı, gürültülü ve durağan olmayan (non-stationary) finansal zaman serileri üzerinde, varyansı düşüren topluluk (ensemble) yöntemleri (Random Forest, Gradient Boosting) mi, yoksa karmaşık zamansal bağımlılıkları modelleyen derin öğrenme mimarileri (LSTM) mi daha dayanıklı (robust) sonuçlar üretmektedir?
3.  **Çok Modlu Entegrasyon:** Sayısal teknik indikatörler ile metinsel duygu skorlarının birleşimi, tekil modalitelere (unimodal) göre tahmin başarısını artırmakta mıdır?

Bu çalışma, yatırımcıların ve finansal analistlerin karar destek mekanizmalarında kullanılabilecek, haber odaklı ve veri güdümlü bir yapay zeka hattı (pipeline) sunmayı hedeflemektedir. Raporun ilerleyen bölümlerinde; literatürdeki benzer çalışmalar, kullanılan veri setlerinin detaylı analizi, metodoloji, model mimarileri ve elde edilen deneysel bulgular detaylıca tartışılacaktır.

2. # Literatür Taraması

Hisse senedi tahmin problemi, literatürde on yıllardır çalışılan, ancak hala kesin bir çözüme ulaşılamamış açık bir problemdir. Çalışmalar zamanla istatistiksel modellerden (ARIMA, GARCH), makine öğrenmesine (SVM, RF) ve günümüzde derin öğrenmeye (LSTM, Transformer) doğru evrilmiştir.

1.  **Sosyal Medya ve Piyasa Tahmini:** Bollen, Mao ve Zeng (2011), "Twitter mood predicts the stock market" başlıklı çığır açan çalışmalarında, Twitter üzerindeki milyonlarca tweet'in duygu analizini yaparak, toplumun genel duygu durumunun (sakinlik, mutluluk vb.) Dow Jones Sanayi Endeksi'nin kapanış değerleri ile %87.6'ya varan oranda korelasyon gösterdiğini iddia etmişlerdir [1]. Bu çalışma, "Public Mood" (Halkın Duygu Durumu) kavramının finansal tahminlerde öncü bir gösterge olabileceğini kanıtlamıştır.
2.  **Derin Öğrenme ve LSTM:** Finansal veriler doğası gereği zaman serisi verileridir (Time-Series Data). Selvin ve arkadaşları (2017), hisse senedi verilerindeki uzun vadeli zamansal bağımlılıkları (temporal dependencies) yakalamak için LSTM (Long Short-Term Memory) ağlarının, geleneksel RNN ve CNN modellerine göre daha üstün olduğunu göstermişlerdir [2]. LSTM'in "unutma kapıları" (forget gates) sayesinde, model geçmişteki önemli fiyat hareketlerini hafızasında tutabilmekte ve gürültüyü filtreleyebilmektedir.
3.  **Alan Özelleşmiş Dil Modelleri (Domain-Specific LLMs):** Genel amaçlı dil modelleri (örneğin standart BERT), finansal terminolojiyi anlamakta zorlanabilmektedir. Araci (2019), "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models" çalışmasında, Reuters gibi finansal haber kaynakları üzerinde eğitilen FinBERT modelinin, finansal bağlamdaki duygu analizinde (örneğin "bullish", "bearish", "default" gibi terimlerin yorumlanmasında) standart BERT modeline göre çok daha yüksek F1-Score elde ettiğini göstermiştir [3]. Projemizde bu nedenle genel bir duygu analizi modeli yerine FinBERT tercih edilmiştir.

3. # Veri Seti, Veri Karakteristikleri ve Öznitelikler

Projede kullanılan veri seti, farklı modalitelerden (sayısal ve metinsel) gelen verilerin zaman ekseninde hizalanmasıyla (alignment) oluşturulmuştur.

1.  **Veri Kaynakları:**
    *   **Teknik (Finansal) Veriler:** `yfinance` kütüphanesi kullanılarak, AAPL, MSFT ve NVDA hisse senetleri için günlük periyotta; **Açılış (Open), Yüksek (High), Düşük (Low), Kapanış (Close)** fiyatları ve **İşlem Hacmi (Volume)** verileri çekilmiştir.
    *   **Temel (Metinsel) Veriler:** Haber kaynağı olarak Hugging Face platformunda yer alan `benstaf/FNSPID-filtered-nasdaq-100` veri seti kullanılmıştır [4]. Bu veri seti, RSS beslemeleri ve web kazıma yöntemleriyle toplanmış finansal haber başlıklarını içermektedir.

2.  **Öznitelik Mühendisliği (Feature Engineering):**
    Ham veriler doğrudan modellere verilemeyeceği için kapsamlı bir ön işleme ve öznitelik çıkarımı süreci uygulanmıştır:
    *   **Teknik İndikatörler:** Fiyat verilerinden teknik analizde sıkça kullanılan türetilmiş öznitelikler hesaplanmıştır:
        *   *RSI (Relative Strength Index):* Hissenin aşırı alım veya aşırı satım bölgesinde olup olmadığını gösterir.
        *   *MACD (Moving Average Convergence Divergence):* Kısa ve uzun vadeli hareketli ortalamaların farkını alarak trendin gücünü ve yönünü belirtir.
        *   *Bollinger Bantları:* Piyasa volatilitesini ölçmek için kullanılır.
        *   *SMA (Basit Hareketli Ortalamalar):* 20 ve 50 günlük ortalamalar ile genel trend yönü belirlenmiştir.
    *   **Duygu Skoru Çıkarımı:** Haber metinleri, `ProsusAI/finbert` modeli kullanılarak analiz edilmiştir. FinBERT, her bir haber başlığı için bir "Logit" vektörü üretir ve Softmax fonksiyonu ile bu vektör "Pozitif", "Negatif" ve "Nötr" sınıflarına ait olasılıklara dönüştürülür. Elde edilen bu olasılıklar (örneğin: Pozitif=0.85, Negatif=0.05, Nötr=0.10) veri setine sayısal sütunlar olarak eklenmiştir.

3.  **Veri Normalizasyonu ve Bölümleme:**
    *   Farklı ölçeklerdeki verilerin (örneğin Fiyat: 150$, Hacim: 50.000.000, Duygu: 0-1) modelleri yanıltmaması için `StandardScaler` (Z-Score Normalizasyonu) uygulanarak tüm veriler ortalaması 0, standart sapması 1 olacak şekilde ölçeklendirilmiştir.
    *   **Veri Bölümleme:** Zaman serisi verilerinde "geleceği kullanarak geçmişi tahmin etme" (data leakage) hatasına düşmemek için rastgele karıştırma (shuffle) yapılmamıştır. Verilerin ilk %80'lik tarihsel dilimi **Eğitim Seti (Training Set)**, son %20'lik dilimi ise **Test Seti (Test Set)** olarak ayrılmıştır.

4.  **Hedef Değişken (Target Variable):**
    Problem ikili sınıflandırma (Binary Classification) olarak modellenmiştir:
    *   `Target = 1`: Eğer (Yarının Kapanış Fiyatı) > (Bugünün Kapanış Fiyatı) ise. (Yükseliş / Up)
    *   `Target = 0`: Diğer durumlar. (Düşüş veya Yatay / Down)

4. # Kullanılan Modeller ve Metodoloji

Çalışma kapsamında, problemin yapısına en uygun algoritmayı belirlemek amacıyla beş farklı model mimarisi test edilmiştir:

1.  **Logistic Regression (Lojistik Regresyon):** Doğrusal bir sınıflandırıcıdır. Modelin karmaşık olmayan yapısı, onu iyi bir referans (baseline) noktası yapar. Eğer karmaşık modeller Lojistik Regresyonu geçemiyorsa, veride doğrusal olmayan güçlü bir ilişki olmadığı anlaşılabilir.
2.  **Random Forest (Rastgele Orman):** Çok sayıda karar ağacının (Decision Tree) bir araya gelmesiyle oluşan bir topluluk öğrenme (ensemble) yöntemidir. Her bir ağaç, veri setinin ve özniteliklerin rastgele bir alt kümesiyle eğitilir ve sonuçlar çoğunluk oylamasıyla birleştirilir. Bu "Bagging" (Bootstrap Aggregating) yöntemi, modelin varyansını düşürür ve aşırı öğrenmeye (overfitting) karşı büyük direnç sağlar. Gürültülü finansal veriler için ideal adaylardan biridir.
3.  **Gradient Boosting & XGBoost:** Bu yöntemler, "Boosting" prensibine dayanır. Modeller sırayla eğitilir; her yeni model, bir önceki modelin yaptığı hataları düzeltmeye odaklanır. XGBoost, bu sürecin optimize edilmiş, paralelleştirilmiş ve düzenlileştirilmiş (regularized) versiyonudur. Genellikle yarışmalarda (Kaggle vb.) en yüksek performansı veren algoritmadır.
4.  **LSTM (Long Short-Term Memory):** Yinelemeli Sinir Ağları (RNN) ailesinin özel bir üyesidir. Standart yapay sinir ağlarının aksine, LSTM'ler bir "state" (hafıza) hücresine sahiptir ve bu sayede verinin sıralı yapısını ve zaman içindeki değişimini modelleyebilir. Projede, geçmiş 10 günün (timesteps=10) verisine bakarak 11. günü tahmin eden bir kayan pencere (sliding window) yapısı kullanılmıştır.

5. # Test Sonuçları, Yorumlar ve Tartışma

Geliştirilen modeller, ayrılan test veri seti üzerinde değerlendirilmiş ve performansları "Accuracy" (Doğruluk), "F1-Score", "Precision" (Kesinlik) ve "Recall" (Duyarlılık) metrikleri ile ölçülmüştür. Elde edilen nicel sonuçlar Tablo 1'de detaylandırılmıştır.

**Tablo 1: Modellerin Test Performans Karşılaştırması**

| Model | Test Accuracy (Doğruluk) | Test F1-Score | Test Precision | Test Recall |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **0.5337** | 0.6218 | **0.5362** | 0.7400 |
| Logistic Regression | 0.5181 | **0.6826** | 0.5181 | **1.0000** |
| Gradient Boosting | 0.5181 | 0.6517 | 0.5210 | 0.8700 |
| XGBoost | 0.5078 | 0.6713 | 0.5132 | 0.9700 |
| LSTM | 0.5082 | 0.5055 | 0.5227 | 0.4894 |

**Sonuçların Analizi ve Tartışma:**

1.  **En Başarılı Model Analizi:** Genel doğruluk (Accuracy) metriği baz alındığında, **Random Forest** %53.37 ile en yüksek performansı göstermiştir. Bu oran, yazı-tura atarak (%50) yapılacak tahminden marjinal olarak daha iyidir. Ancak finansal piyasalarda %53-55 bandındaki tutarlı bir doğruluk, uzun vadede karlı stratejiler oluşturmak için (işlem maliyetleri düşükse) anlamlı kabul edilebilir. Random Forest'ın başarısı, veri setindeki gürültüye rağmen karar ağaçlarının çeşitliliği sayesinde (ensemble etkisi) varyansı düşürebilmesine bağlanmıştır.
2.  **Lojistik Regresyonun Yanıltıcı F1 Skoru:** Tabloda Lojistik Regresyonun F1-Skoru %68.26 ile en yüksek görünmektedir. Ancak detaylara bakıldığında, "Recall" değerinin 1.00 (%100) olduğu görülür. Bu durum, modelin test setindeki **tüm** örneklere "YÜKSELİŞ" (Sınıf 1) tahmini yaptığını gösterir. Model, verideki dengesizliği veya dağılımı kullanarak "her zaman artacak" diyerek güvenli yolu seçmiştir (Majority Class Classifier). Bu, modelin gerçek bir öğrenme gerçekleştirmediğini ve piyasa düşüşlerini asla tahmin edemeyeceğini gösterir; dolayısıyla pratik kullanımda değersizdir.
3.  **LSTM ve Derin Öğrenmenin Başarısızlığı:** Beklentilerin aksine, projenin en karmaşık modeli olan LSTM, %50.82 doğruluk ile neredeyse rastgele tahmin seviyesinde kalmıştır. Bunun temel nedenleri şunlardır:
    *   **Veri Yetersizliği:** Derin öğrenme modelleri, genelleme yapabilmek için (Feature Extraction) çok büyük veri setlerine ihtiyaç duyar. Projedeki günlük veri sayısı (yaklaşık 500-600 gün) LSTM'in parametrelerini optimize etmek için yetersiz kalmıştır.
    *   **Stokastik Yapı:** Hisse fiyatları deterministik (belirli) bir desen izlemez. LSTM, geçmiş deseni ezberlemeye çalışırken (overfitting), test setindeki yeni ve kaotik hareketleri tahmin etmekte başarısız olmuştur.
4.  **XGBoost Performansı:** XGBoost, eğitim setinde yüksek başarı gösterse de test setinde %50.78'e düşmüştür. Bu durum, modelin eğitim verisindeki gürültüyü "gerçek sinyal" zannederek öğrendiği (overfitting) ve test setinde genelleme yapamadığı şeklinde yorumlanabilir.

6. # Sonuçlar ve Gelecek Çalışmalar

Bu çalışmada, finansal haber akışı ile teknik analiz verilerini birleştiren çok modlu bir yapay zeka sistemi tasarlanmış ve test edilmiştir. Çalışmanın temel bulguları şunlardır:

1.  **Model Karmaşıklığı ≠ Başarı:** Finansal zaman serisi tahmininde, her zaman en karmaşık modelin en iyi sonucu vermediği gözlemlenmiştir. Basit, yorumlanabilir ve varyansı düşük **Random Forest** gibi modeller, sınırlı veri setlerinde LSTM gibi derin ağlardan daha iyi performans göstermiştir.
2.  **Duygu Analizinin Sınırları:** FinBERT ile haberlerden çıkarılan duygu öznitelikleri modele entegre edilmiş olsa da, tek başına tahmin doğruluğunu radikal bir şekilde (%60-70 bandına) taşımaya yetmemiştir. Bu durum, günlük haber başlıklarının piyasa fiyatını açıklayan faktörlerin sadece küçük bir kısmı olduğunu göstermektedir.

**Gelecek Çalışmalar İçin Öneriler:**
*   **Veri Boyutunun Artırılması:** Günlük veriler yerine saatlik veya dakikalık (intraday) veriler kullanılarak veri seti boyutu ve detay seviyesi artırılabilir.
*   **İleri Düzey LLM Kullanımı:** Haber metinlerinin sadece başlıkları yerine tam metinleri, GPT-4 veya Llama-3 gibi daha büyük bağlam (context) işleyebilen modellerle analiz edilerek daha derinlemesine anlam çıkarımı yapılabilir.
*   **Zincirleme Düşünce (Chain of Thought):** Haberlerin birbirleriyle ilişkisini modelleyen graph (çizge) tabanlı yaklaşımlar denenebilir.

7. # Referanslar

[1] J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," *Journal of Computational Science*, vol. 2, no. 1, pp. 1-8, 2011.
[2] S. Selvin et al., "Stock Price Prediction Using LSTM, RNN and CNN-Sliding Windows Model," in *IEEE International Conference*, 2017.
[3] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," *arXiv preprint arXiv:1908.10063*, 2019.
[4] Hugging Face Datasets, "FNSPID-filtered-nasdaq-100," 2024.
[5] Yahoo Finance API Documentation.
