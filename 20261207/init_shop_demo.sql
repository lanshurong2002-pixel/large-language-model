-- Text-to-SQL 作业演示库
CREATE DATABASE IF NOT EXISTS shop_demo DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE shop_demo;

DROP TABLE IF EXISTS products;
CREATE TABLE products (
    id          INT AUTO_INCREMENT COMMENT '商品编号',
    name        VARCHAR(100) NOT NULL COMMENT '商品名称',
    category    VARCHAR(50)  NOT NULL COMMENT '商品分类',
    brand       VARCHAR(50)  NOT NULL COMMENT '品牌',
    price       DECIMAL(10,2) NOT NULL COMMENT '单价(元)',
    stock       INT NOT NULL COMMENT '库存数量',
    sales       INT NOT NULL COMMENT '累计销量',
    created_at  DATE COMMENT '上架日期',
    PRIMARY KEY (id)
) COMMENT='商品表';

INSERT INTO products (name, category, brand, price, stock, sales, created_at) VALUES
('纯牛奶250ml*12盒', '乳品', '蒙牛', 39.90, 120, 860, '2026-09-01'),
('原味酸奶1kg桶装', '乳品', '伊利', 25.50, 80, 430, '2026-09-05'),
('全麦面包400g', '烘焙', '桃李', 12.80, 60, 310, '2026-09-10'),
('袋装大米5kg', '粮油', '金龙鱼', 49.90, 95, 520, '2026-08-20'),
('压榨花生油1.8L', '粮油', '鲁花', 89.00, 40, 260, '2026-08-25'),
('矿泉水550ml*24瓶', '饮品', '农夫山泉', 24.00, 200, 1200, '2026-09-12'),
('橙汁饮料1L', '饮品', '美汁源', 13.90, 70, 350, '2026-09-15'),
('原味坚果混合装500g', '零食', '三只松鼠', 45.80, 55, 290, '2026-09-18'),
('薯片番茄味104g', '零食', '乐事', 6.50, 150, 760, '2026-09-20'),
('抽纸3层12包', '日用', '维达', 19.90, 180, 640, '2026-08-30'),
('洗衣液3kg', '日用', '蓝月亮', 32.90, 90, 410, '2026-09-03'),
('洗手液500g', '日用', '舒肤佳', 15.80, 110, 380, '2026-09-08'),
('罐装咖啡280ml', '饮品', '雀巢', 7.90, 130, 520, '2026-09-22'),
('挂面1kg', '粮油', '陈克明', 9.90, 75, 280, '2026-09-11'),
('草莓果酱300g', '烘焙', '丘比', 18.50, 35, 150, '2026-09-25');
