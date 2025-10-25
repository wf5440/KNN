use std::collections::HashMap;
use std::cmp::Ordering;
use std::f64;

/// 日志级别
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

/// 日志配置
static mut LOG_LEVEL: LogLevel = LogLevel::Info;
static mut ENABLE_LOGGING: bool = true;

/// 设置日志级别
pub fn set_log_level(level: LogLevel) {
    unsafe {
        LOG_LEVEL = level;
    }
}

/// 启用/禁用日志
pub fn enable_logging(enabled: bool) {
    unsafe {
        ENABLE_LOGGING = enabled;
    }
}

/// 规范化日志函数
fn log(level: LogLevel, module: &str, message: &str) {
    unsafe {
        if !ENABLE_LOGGING || (level as u8) < (LOG_LEVEL as u8) {
            return;
        }
    }

    let prefix = match level {
        LogLevel::Debug => "🐛 DEBUG",
        LogLevel::Info => "💻 INFO",
        LogLevel::Warn => "⚠️ WARN",
        LogLevel::Error => "❌ ERROR",
    };

    println!("{} [{}] {}", prefix, module, message);
}

/// K-近邻分类器
#[derive(Debug)]
pub struct KNearestNeighbors {
    k: usize,
    training_features: Vec<Vec<f64>>,
    training_labels: Vec<String>,
}

impl KNearestNeighbors {
    /// 创建新的 KNN 分类器
    pub fn new(k: usize) -> Self {
        log(LogLevel::Debug, "KNN::new", &format!("创建 KNN 分类器，k={}", k));
        
        if k == 0 {
            log(LogLevel::Warn, "KNN::new", "k 参数为 0，这可能影响模型性能");
        }
        
        Self {
            k,
            training_features: Vec::new(),
            training_labels: Vec::new(),
        }
    }

    /// 训练 KNN 模型
    pub fn fit(&mut self, features: &[Vec<f64>], labels: &[String]) -> Result<(), String> {
        log(LogLevel::Info, "KNN::fit", "开始训练模型");
        
        // 验证输入数据
        self.validate_training_data(features, labels)?;
        
        // 保存训练数据
        self.training_features = features.to_vec();
        self.training_labels = labels.to_vec();
        
        log(LogLevel::Info, "KNN::fit", 
            &format!("训练完成: {} 个样本, {} 维特征", 
                    self.training_features.len(), 
                    if !self.training_features.is_empty() { 
                        self.training_features[0].len() 
                    } else { 0 }));
        
        Ok(())
    }

    /// 验证训练数据
    fn validate_training_data(&self, features: &[Vec<f64>], labels: &[String]) -> Result<(), String> {
        log(LogLevel::Debug, "KNN::validate", "验证训练数据");
        
        if features.len() != labels.len() {
            let msg = format!("特征和标签数量不匹配: {} != {}", features.len(), labels.len());
            log(LogLevel::Error, "KNN::validate", &msg);
            return Err(msg);
        }

        if features.is_empty() {
            log(LogLevel::Error, "KNN::validate", "训练数据为空");
            return Err("Training data cannot be empty".to_string());
        }

        let feature_len = features[0].len();
        for (i, feature) in features.iter().enumerate() {
            if feature.len() != feature_len {
                let msg = format!("特征维度不一致: 第0个有{}维, 第{}个有{}维", 
                                feature_len, i, feature.len());
                log(LogLevel::Error, "KNN::validate", &msg);
                return Err(msg);
            }
        }

        Ok(())
    }

    /// 预测单个样本类别
    pub fn predict(&self, features: &[f64]) -> Result<String, String> {
        log(LogLevel::Debug, "KNN::predict", "预测单个样本");
        
        self.validate_prediction_data(features)?;
        
        let neighbors = self.find_nearest_neighbors(features);
        let prediction = self.majority_vote(&neighbors);
        
        log(LogLevel::Debug, "KNN::predict", &format!("预测结果: {}", prediction));
        Ok(prediction)
    }

    /// 验证预测数据
    fn validate_prediction_data(&self, features: &[f64]) -> Result<(), String> {
        if self.training_features.is_empty() {
            log(LogLevel::Error, "KNN::validate_prediction", "模型未训练");
            return Err("Model not trained".to_string());
        }

        let expected_dim = self.training_features[0].len();
        if features.len() != expected_dim {
            let msg = format!("特征维度不匹配: 期望 {}, 实际 {}", expected_dim, features.len());
            log(LogLevel::Error, "KNN::validate_prediction", &msg);
            return Err(msg);
        }

        Ok(())
    }

    /// 批量预测
    pub fn predict_batch(&self, features: &[Vec<f64>]) -> Result<Vec<String>, String> {
        log(LogLevel::Info, "KNN::predict_batch", 
            &format!("批量预测 {} 个样本", features.len()));
        
        let mut results = Vec::with_capacity(features.len());
        
        for (i, feature) in features.iter().enumerate() {
            log(LogLevel::Debug, "KNN::predict_batch", 
                &format!("预测第 {} 个样本", i + 1));
            results.push(self.predict(feature)?);
        }
        
        log(LogLevel::Info, "KNN::predict_batch", "批量预测完成");
        Ok(results)
    }

    /// 计算欧几里得距离
    fn euclidean_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        log(LogLevel::Debug, "KNN::distance", 
            &format!("计算欧几里得距离: {} 维向量", a.len()));
        
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// 计算曼哈顿距离
    #[allow(dead_code)]
    fn manhattan_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        log(LogLevel::Debug, "KNN::distance", 
            &format!("计算曼哈顿距离: {} 维向量", a.len()));
        
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .sum()
    }

    /// 查找最近的 k 个邻居
    fn find_nearest_neighbors(&self, features: &[f64]) -> Vec<&String> {
        log(LogLevel::Debug, "KNN::neighbors", "查找最近邻居");
        
        let mut distances: Vec<(f64, &String)> = self.training_features
            .iter()
            .zip(self.training_labels.iter())
            .map(|(train_feat, label)| {
                let distance = self.euclidean_distance(train_feat, features);
                (distance, label)
            })
            .collect();

        // 按距离排序
        distances.sort_by(|a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal)
        });

        // 取前 k 个邻居
        let neighbors: Vec<_> = distances
            .into_iter()
            .take(self.k)
            .map(|(_, label)| label)
            .collect();
        
        log(LogLevel::Debug, "KNN::neighbors", 
            &format!("找到 {} 个最近邻居", neighbors.len()));
        
        neighbors
    }

    /// 多数投票
    fn majority_vote(&self, neighbors: &[&String]) -> String {
        log(LogLevel::Debug, "KNN::vote", "进行多数投票");
        
        let mut votes = HashMap::new();
        for &label in neighbors {
            *votes.entry(label).or_insert(0) += 1;
        }

        let result = votes
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(label, _)| label.clone())
            .expect("No neighbors found");
        
        log(LogLevel::Debug, "KNN::vote", &format!("投票结果: {}", result));
        result
    }

    /// 计算模型准确率
    pub fn accuracy(&self, test_features: &[Vec<f64>], test_labels: &[String]) -> Result<f64, String> {
        log(LogLevel::Info, "KNN::accuracy", "计算模型准确率");
        
        if test_features.len() != test_labels.len() {
            let msg = format!("测试数据不匹配: {} != {}", test_features.len(), test_labels.len());
            log(LogLevel::Error, "KNN::accuracy", &msg);
            return Err(msg);
        }

        let predictions = self.predict_batch(test_features)?;
        let correct_predictions = predictions
            .iter()
            .zip(test_labels.iter())
            .filter(|(pred, actual)| pred == actual)
            .count();

        let accuracy = correct_predictions as f64 / test_labels.len() as f64;
        
        log(LogLevel::Info, "KNN::accuracy", 
            &format!("准确率: {:.2}% ({} / {})", 
                    accuracy * 100.0, correct_predictions, test_labels.len()));
        
        Ok(accuracy)
    }

    /// 获取模型信息
    pub fn info(&self) -> String {
        if self.training_features.is_empty() {
            "Model not trained".to_string()
        } else {
            format!(
                "KNN Model: k={}, training_samples={}, feature_dim={}",
                self.k,
                self.training_features.len(),
                self.training_features[0].len()
            )
        }
    }
}

/// 数据预处理模块
pub mod preprocessing {
    use super::log;
    use super::LogLevel;

    /// 计算均值
    pub fn mean(values: &[f64]) -> f64 {
        log(LogLevel::Debug, "Preprocessing::mean", 
            &format!("计算 {} 个值的均值", values.len()));
        
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// 计算标准差
    pub fn standard_deviation(values: &[f64]) -> f64 {
        log(LogLevel::Debug, "Preprocessing::std", 
            &format!("计算 {} 个值的标准差", values.len()));
        
        let mean_val = mean(values);
        let variance = values.iter()
            .map(|&x| (x - mean_val).powi(2))
            .sum::<f64>() / values.len() as f64;
        variance.sqrt()
    }

    /// 标准化特征
    pub fn standardize_features(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
        log(LogLevel::Info, "Preprocessing::standardize", 
            &format!("标准化 {} 个特征向量", features.len()));
        
        if features.is_empty() {
            log(LogLevel::Warn, "Preprocessing::standardize", "输入特征为空");
            return Ok(Vec::new());
        }

        let n_features = features[0].len();
        let mut standardized = vec![vec![0.0; n_features]; features.len()];

        for feature_idx in 0..n_features {
            log(LogLevel::Debug, "Preprocessing::standardize", 
                &format!("标准化第 {} 个特征维度", feature_idx + 1));
            
            let values: Result<Vec<f64>, String> = features.iter()
                .map(|v| {
                    if v.len() != n_features {
                        Err("All feature vectors must have the same length".to_string())
                    } else {
                        Ok(v[feature_idx])
                    }
                })
                .collect();
            
            let values = values?;
            let mean_val = mean(&values);
            let std_dev = standard_deviation(&values);

            for i in 0..features.len() {
                standardized[i][feature_idx] = if std_dev > 1e-10 {
                    (features[i][feature_idx] - mean_val) / std_dev
                } else {
                    0.0
                };
            }
        }

        log(LogLevel::Info, "Preprocessing::standardize", "特征标准化完成");
        Ok(standardized)
    }

    /// 最小-最大缩放特征
    pub fn min_max_scaling(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
        log(LogLevel::Info, "Preprocessing::min_max", 
            &format!("最小-最大缩放 {} 个特征向量", features.len()));
        
        if features.is_empty() {
            log(LogLevel::Warn, "Preprocessing::min_max", "输入特征为空");
            return Ok(Vec::new());
        }

        let n_features = features[0].len();
        let mut normalized = vec![vec![0.0; n_features]; features.len()];

        for feature_idx in 0..n_features {
            log(LogLevel::Debug, "Preprocessing::min_max", 
                &format!("缩放第 {} 个特征维度", feature_idx + 1));
            
            let values: Result<Vec<f64>, String> = features.iter()
                .map(|v| {
                    if v.len() != n_features {
                        Err("All feature vectors must have the same length".to_string())
                    } else {
                        Ok(v[feature_idx])
                    }
                })
                .collect();
            
            let values = values?;
            let min_val = values.iter().fold(f64::INFINITY, |a, &b| a.min(b));
            let max_val = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let range = max_val - min_val;

            for i in 0..features.len() {
                normalized[i][feature_idx] = if range > 1e-10 {
                    (features[i][feature_idx] - min_val) / range
                } else {
                    0.5
                };
            }
        }

        log(LogLevel::Info, "Preprocessing::min_max", "特征缩放完成");
        Ok(normalized)
    }
}

fn main() {
    println!("🎯 K-近邻算法演示（纯 Rust 标准库实现）");
    
    // 配置日志
    set_log_level(LogLevel::Info);
    
    println!("\n示例1：简单二维数据分类");
    demo_simple_classification();

    println!("\n示例2：鸢尾花数据集简化版");
    demo_iris_dataset();
}

fn demo_simple_classification() {
    println!("\n--- 示例1: 简单二维数据分类 ---");
    
    let features = vec![
        vec![1.0, 1.1], vec![1.0, 1.0], vec![0.0, 0.0], vec![0.0, 0.1],
        vec![5.0, 5.0], vec![5.1, 5.2], vec![4.9, 4.8],
    ];
    
    let labels = vec![
        "A".to_string(), "A".to_string(), "A".to_string(), "A".to_string(),
        "B".to_string(), "B".to_string(), "B".to_string(),
    ];
    
    let mut knn = KNearestNeighbors::new(3);
    
    if let Err(e) = knn.fit(&features, &labels) {
        println!("❌ 训练失败: {}", e);
        return;
    }
    
    let test_points = vec![
        vec![0.5, 0.5], vec![5.2, 5.1], vec![2.0, 2.0],
    ];

    for (i, point) in test_points.iter().enumerate() {
        match knn.predict(point) {
            Ok(prediction) => println!("测试点 {}: {:?} -> 类别 {}", i + 1, point, prediction),
            Err(e) => println!("测试点 {}: 预测失败 - {}", i + 1, e),
        }
    }
    
    let test_features = vec![vec![0.2, 0.3], vec![5.3, 5.4], vec![1.2, 1.3]];
    let test_labels = vec!["A".to_string(), "B".to_string(), "A".to_string()];
    
    match knn.accuracy(&test_features, &test_labels) {
        Ok(accuracy) => println!("\n🎯 模型准确率: {:.2}%", accuracy * 100.0),
        Err(e) => println!("\n❌ 准确率计算失败: {}", e),
    }
}

fn demo_iris_dataset() {
    println!("\n--- 示例2: 鸢尾花数据集简化版 ---");
    
    let features = vec![
        vec![5.1, 3.5, 1.4, 0.2], vec![4.9, 3.0, 1.4, 0.2], vec![4.7, 3.2, 1.3, 0.2],
        vec![7.0, 3.2, 4.7, 1.4], vec![6.4, 3.2, 4.5, 1.5], vec![6.9, 3.1, 4.9, 1.5],
        vec![6.3, 3.3, 6.0, 2.5], vec![5.8, 2.7, 5.1, 1.9], vec![7.1, 3.0, 5.9, 2.1],
    ];
    
    let labels = vec![
        "setosa".to_string(), "setosa".to_string(), "setosa".to_string(),
        "versicolor".to_string(), "versicolor".to_string(), "versicolor".to_string(),
        "virginica".to_string(), "virginica".to_string(), "virginica".to_string(),
    ];

    let standardized_features = match preprocessing::standardize_features(&features) {
        Ok(feats) => feats,
        Err(e) => {
            println!("❌ 数据标准化失败: {}", e);
            return;
        }
    };
   
    let mut knn = KNearestNeighbors::new(3);
    
    if let Err(e) = knn.fit(&standardized_features, &labels) {
        println!("❌ 训练失败: {}", e);
        return;
    }
   
    let new_samples = vec![
        vec![5.7, 3.0, 4.2, 1.2], vec![5.0, 3.5, 1.5, 0.3], vec![6.5, 3.0, 5.5, 2.0],
    ];
    
    let standardized_test = match preprocessing::standardize_features(&new_samples) {
        Ok(feats) => feats,
        Err(e) => {
            println!("❌ 测试数据标准化失败: {}", e);
            return;
        }
    };

    for (i, sample) in standardized_test.iter().enumerate() {
        match knn.predict(sample) {
            Ok(prediction) => println!("样本 {} -> 预测类别: {}", i + 1, prediction),
            Err(e) => println!("样本 {}: 预测失败 - {}", i + 1, e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_knn_basic() {
        let mut knn = KNearestNeighbors::new(3);
        let features = vec![
            vec![1.0, 2.0], vec![2.0, 3.0], vec![3.0, 4.0],
            vec![8.0, 7.0], vec![9.0, 8.0],
        ];
        let labels = vec![
            "A".to_string(), "A".to_string(), "A".to_string(),
            "B".to_string(), "B".to_string(),
        ];
        
        knn.fit(&features, &labels).unwrap();
        assert_eq!(knn.predict(&[2.5, 3.5]).unwrap(), "A");
        assert_eq!(knn.predict(&[8.5, 7.5]).unwrap(), "B");
    }

    #[test]
    fn test_euclidean_distance() {
        let knn = KNearestNeighbors::new(1);
        let dist = knn.euclidean_distance(&[0.0, 0.0], &[3.0, 4.0]);
        assert!((dist - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_manhattan_distance() {
        let knn = KNearestNeighbors::new(1);
        let dist = knn.manhattan_distance(&[0.0, 0.0], &[3.0, 4.0]);
        assert!((dist - 7.0).abs() < 1e-10);
    }
}