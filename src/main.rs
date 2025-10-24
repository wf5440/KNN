use std::collections::HashMap;
use std::cmp::Ordering;
use std::f64;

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
        if k == 0 {
            panic!("k must be greater than 0");
        }
        Self {
            k,
            training_features: Vec::new(),
            training_labels: Vec::new(),
        }
    }

    /// 训练模型（KNN 只是存储训练数据）
    pub fn fit(&mut self, features: &[Vec<f64>], labels: &[String]) -> Result<(), String> {
        if features.len() != labels.len() {
            return Err("Features and labels must have the same length".to_string());
        }
        if features.is_empty() {
            return Err("Training data cannot be empty".to_string());
        }

        let feature_len = features[0].len();
        for (i, feature) in features.iter().enumerate() {
            if feature.len() != feature_len {
                return Err(format!("All feature vectors must have the same dimension. First has {}, but {}th has {}", feature_len, i, feature.len()));
            }
        }

        self.training_features = features.to_vec();
        self.training_labels = labels.to_vec();
        Ok(())
    }

    /// 预测单个样本的类别
    pub fn predict(&self, features: &[f64]) -> Result<String, String> {
        if self.training_features.is_empty() {
            return Err("Model not trained".to_string());
        }
        if features.len() != self.training_features[0].len() {
            return Err(format!("Feature dimension mismatch. Expected {}, got {}", self.training_features[0].len(), features.len()));
        }

        let neighbors = self.find_nearest_neighbors(features);
        Ok(self.majority_vote(&neighbors))
    }

    /// 预测多个样本
    pub fn predict_batch(&self, features: &[Vec<f64>]) -> Result<Vec<String>, String> {
        let mut results = Vec::with_capacity(features.len());
        for feature in features {
            results.push(self.predict(feature)?);
        }
        Ok(results)
    }

    /// 计算欧几里得距离
    fn euclidean_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// 计算曼哈顿距离（可选距离度量）
    #[allow(dead_code)]
    fn manhattan_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .sum()
    }

    /// 找到最近的 k 个邻居
    fn find_nearest_neighbors(&self, features: &[f64]) -> Vec<&String> {
        let mut distances: Vec<(f64, &String)> = self.training_features
            .iter()
            .zip(self.training_labels.iter())
            .map(|(train_feat, label)| {
                let distance = self.euclidean_distance(train_feat, features);
                (distance, label)
            })
            .collect();

        distances.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
        });

        distances
            .into_iter()
            .take(self.k)
            .map(|(_, label)| label)
            .collect()
    }

    /// 多数投票决定最终类别
    fn majority_vote(&self, neighbors: &[&String]) -> String {
        let mut votes = HashMap::new();

        for &label in neighbors {
            *votes.entry(label).or_insert(0) += 1;
        }

        votes
            .into_iter()
            .max_by_key(|&(_, count)| count)
            .map(|(label, _)| label.clone())
            .expect("No neighbors found")
    }

    /// 计算模型准确率
    pub fn accuracy(&self, test_features: &[Vec<f64>], test_labels: &[String]) -> Result<f64, String> {
        if test_features.len() != test_labels.len() {
            return Err("Test features and labels must have the same length".to_string());
        }

        let predictions = self.predict_batch(test_features)?;
        let correct_predictions = predictions
            .iter()
            .zip(test_labels.iter())
            .filter(|(pred, actual)| pred == actual)
            .count();

        Ok(correct_predictions as f64 / test_labels.len() as f64)
    }

    /// 获取模型信息
    pub fn info(&self) -> String {
        if self.training_features.is_empty() {
            return "Model not trained".to_string();
        }

        format!(
            "KNN Model: k={}, training_samples={}, feature_dim={}",
            self.k,
            self.training_features.len(),
            self.training_features[0].len()
        )
    }
}

/// 数据预处理工具
pub mod preprocessing {
    /// 计算均值
    pub fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// 计算标准差
    pub fn standard_deviation(values: &[f64]) -> f64 {
        let mean_val = mean(values);
        let variance = values.iter()
            .map(|&x| (x - mean_val).powi(2))
            .sum::<f64>() / values.len() as f64;
        variance.sqrt()
    }

    /// 标准化特征（Z-score 标准化）
    pub fn standardize_features(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
        if features.is_empty() {
            return Ok(Vec::new());
        }

        let n_features = features[0].len();
        let mut standardized = Vec::with_capacity(features.len());

        // 初始化标准化后的特征向量
        for _ in 0..features.len() {
            standardized.push(vec![0.0; n_features]);
        }

        for feature_idx in 0..n_features {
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

            for (i, feat) in features.iter().enumerate() {
                standardized[i][feature_idx] = if std_dev > 1e-10 {
                    (feat[feature_idx] - mean_val) / std_dev
                } else {
                    0.0
                };
            }
        }

        Ok(standardized)
    }

    /// 最小-最大归一化
    pub fn min_max_scaling(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
        if features.is_empty() {
            return Ok(Vec::new());
        }

        let n_features = features[0].len();
        let mut normalized = Vec::with_capacity(features.len());

        for _ in 0..features.len() {
            normalized.push(vec![0.0; n_features]);
        }

        for feature_idx in 0..n_features {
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

            for (i, feat) in features.iter().enumerate() {
                normalized[i][feature_idx] = if range > 1e-10 {
                    (feat[feature_idx] - min_val) / range
                } else {
                    0.5
                };
            }
        }

        Ok(normalized)
    }
}

fn main() {
    println!("🎯 K-近邻算法演示（纯 Rust 标准库实现）");

    // 示例1：简单的二维数据分类
    demo_simple_classification();

    // 示例2：鸢尾花数据集简化版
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

    println!("{}", knn.info());

    let test_points = vec![
        vec![0.5, 0.5], vec![5.2, 5.1], vec![2.0, 2.0],
    ];

    println!("\n📊 预测结果:");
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

    println!("📈 数据预处理...");
    let standardized_features = match preprocessing::standardize_features(&features) {
        Ok(feats) => {
            println!("✅ 数据标准化完成");
            feats
        }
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

    println!("\n🌺 鸢尾花预测结果:");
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