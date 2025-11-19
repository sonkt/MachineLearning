using Microsoft.ML; // Thư viện chính của ML.NET
using Microsoft.ML.Data;

namespace MachineLearning
{
    // === BƯỚC 1: ĐỊNH NGHĨA MODEL DỮ LIỆU ===

    /// <summary>
    /// Class chứa dữ liệu ĐẦU VÀO (Bình luận của người dùng)
    /// </summary>
    public class SentimentInput
    {
        // Cột 0: Văn bản bình luận
        [LoadColumn(0)]
        public string CommentText { get; set; }

        // Cột 1: Nhãn (Label): 1 (Tiêu cực) hoặc 0 (Tích cực).
        // Phải là kiểu 'bool' hoặc 'float'. Dùng bool cho dễ hiểu.
        [LoadColumn(1)]
        public bool Label { get; set; }
    }

    /// <summary>
    /// Class chứa kết quả ĐẦU RA (Dự đoán của AI)
    /// </summary>
    public class SentimentPrediction
    {
        // ML.NET sẽ tự động tạo cột này
        [ColumnName("PredictedLabel")]
        public bool Prediction { get; set; } // true = Tiêu cực, false = Tích cực

        public float Probability { get; set; } // Độ tự tin của AI (từ 0 đến 1)
        public float Score { get; set; }
    }


    class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("Bắt đầu ứng dụng Phân loại Cảm xúc ML.NET!");

            // 1. Khởi tạo môi trường ML.NET
            var mlContext = new MLContext(seed: 0);

            // 2. Chuẩn bị dữ liệu mẫu (Thay vì đọc file cho đơn giản)
            var sampleData = new List<SentimentInput>
            {
                // Mẫu Tiêu cực (Label = true)
                new SentimentInput { CommentText = "Sản phẩm này rất tệ, không đáng tiền", Label = true },
                new SentimentInput { CommentText = "Giao hàng quá chậm, bực mình", Label = true },
                new SentimentInput { CommentText = "Tôi ghét dịch vụ này", Label = true },
                new SentimentInput { CommentText = "Trải nghiệm tồi tệ nhất từ trước đến nay", Label = true },
                new SentimentInput { CommentText = "Hoàn toàn thất vọng", Label = true },
                new SentimentInput { CommentText = "Không bao giờ quay lại, quá dở", Label = true },
                new SentimentInput { CommentText = "Chất lượng kém, bị hỏng", Label = true },
                new SentimentInput { CommentText = "Thật là một sự lãng phí tiền bạc", Label = true },
                new SentimentInput { CommentText = "Rất không hài lòng", Label = true },
                new SentimentInput { CommentText = "Quá tệ", Label = true },

                // Mẫu Tích cực (Label = false)
                new SentimentInput { CommentText = "Tuyệt vời! Rất hài lòng", Label = false },
                new SentimentInput { CommentText = "Sản phẩm tốt, giao hàng nhanh", Label = false },
                new SentimentInput { CommentText = "Tôi yêu cửa hàng này", Label = false },
                new SentimentInput { CommentText = "Chất lượng hoàn hảo, sẽ quay lại", Label = false },
                new SentimentInput { CommentText = "Rất khuyến khích mọi người mua", Label = false },
                new SentimentInput { CommentText = "Dịch vụ khách hàng xuất sắc", Label = false },
                new SentimentInput { CommentText = "Đáng đồng tiền bát gạo", Label = false },
                new SentimentInput { CommentText = "Không có gì để chê, 10 điểm", Label = false },
                new SentimentInput { CommentText = "Thật tuyệt vời", Label = false },
                new SentimentInput { CommentText = "Tôi rất thích sản phẩm này", Label = false }
            };

            // 3. Tải dữ liệu vào ML.NET
            IDataView dataView = mlContext.Data.LoadFromEnumerable(sampleData);

            // 4. Định nghĩa Pipeline (Quy trình Xử lý & Huấn luyện)

            // 4.1. Pipeline xử lý dữ liệu:
            // Biến đổi 'CommentText' (văn bản) thành một cột 'Features' (vector số)
            var dataProcessPipeline = mlContext.Transforms.Text.FeaturizeText(
                outputColumnName: "Features",
                inputColumnName: nameof(SentimentInput.CommentText));

            // 4.2. Chọn Thuật toán (Trainer):
            // SdcaLogisticRegression là thuật toán Phân loại 2 lớp (Binary Classification)
            // Nó chạy 100% managed code, hoàn hảo cho M1 và đa nền tảng.
            var trainer = mlContext.BinaryClassification.Trainers.SdcaLogisticRegression(
                labelColumnName: nameof(SentimentInput.Label),
                featureColumnName: "Features");

            // 4.3. Nối pipeline xử lý và thuật toán lại
            var trainingPipeline = dataProcessPipeline.Append(trainer);

            // 5. Huấn luyện mô hình!
            Console.WriteLine("\nBắt đầu huấn luyện mô hình...");
            ITransformer model = trainingPipeline.Fit(dataView);
            Console.WriteLine("Huấn luyện hoàn tất.");

            // 6. Lưu mô hình ra file (Tùy chọn, nhưng nên làm)
            mlContext.Model.Save(model, dataView.Schema, "sentiment_model.zip");

            // 7. Sử dụng mô hình để dự đoán
            Console.WriteLine("\nBắt đầu dự đoán...");

            // Tạo một "cỗ máy dự đoán" (Prediction Engine)
            var predictionEngine = mlContext.Model.CreatePredictionEngine<SentimentInput, SentimentPrediction>(model);

            // Thử dự đoán vài câu mới
            PredictSample(predictionEngine, "Dịch vụ quá tuyệt vời, rất thích"); // Tích cực
            PredictSample(predictionEngine, "Rất thất vọng, quá tệ");          // Tiêu cực
            PredictSample(predictionEngine, "Cũng tạm, không có gì đặc biệt");    // (Xem AI đoán gì)
            PredictSample(predictionEngine, "10 điểm");    // (Xem AI đoán gì)
            PredictSample(predictionEngine, "không ổn");    // (Xem AI đoán gì)
        }

        // Hàm trợ giúp để in kết quả dự đoán
        private static void PredictSample(PredictionEngine<SentimentInput, SentimentPrediction> engine, string comment)
        {
            var input = new SentimentInput { CommentText = comment };
            var prediction = engine.Predict(input);

            Console.WriteLine($"  Bình luận: '{input.CommentText}'");
            Console.WriteLine($"    -> Dự đoán: {(prediction.Prediction ? "Tiêu cực" : "Tích cực")} " +
                              $"(Độ tự tin: {prediction.Probability:P2})");
        }
    }
}