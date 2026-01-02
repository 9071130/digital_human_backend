import matplotlib.pyplot as plt
import numpy as np

# 训练数据
data = [{'loss': 2.9395, 'grad_norm': 2.0451526641845703, 'learning_rate': 0.0, 'epoch': 0.05},                                                  
{'loss': 2.8819, 'grad_norm': 1.9459471702575684, 'learning_rate': 4e-05, 'epoch': 0.1},                                                 
{'loss': 2.8849, 'grad_norm': 1.985203504562378, 'learning_rate': 8e-05, 'epoch': 0.15},                                                 
{'loss': 2.704, 'grad_norm': 1.6748374700546265, 'learning_rate': 0.00012, 'epoch': 0.2},                                                
{'loss': 2.4814, 'grad_norm': 1.7458367347717285, 'learning_rate': 0.00016, 'epoch': 0.24},                                              
{'loss': 2.3253, 'grad_norm': 1.2838214635849, 'learning_rate': 0.0002, 'epoch': 0.29},                                                  
{'loss': 2.1494, 'grad_norm': 1.337961196899414, 'learning_rate': 0.00019642857142857144, 'epoch': 0.34},                                
{'loss': 2.0806, 'grad_norm': 1.8940931558609009, 'learning_rate': 0.00019285714285714286, 'epoch': 0.39},                              
{'loss': 2.0018, 'grad_norm': 0.9466151595115662, 'learning_rate': 0.0001892857142857143, 'epoch': 0.44},                                
{'loss': 1.9492, 'grad_norm': 1.1431984901428223, 'learning_rate': 0.00018571428571428572, 'epoch': 0.49},                               
{'loss': 1.931, 'grad_norm': 0.8200290203094482, 'learning_rate': 0.00018214285714285714, 'epoch': 0.54},                                
{'loss': 1.8853, 'grad_norm': 0.9292005300521851, 'learning_rate': 0.0001785714285714286, 'epoch': 0.59},                                
{'loss': 1.8272, 'grad_norm': 0.6332728862762451, 'learning_rate': 0.000175, 'epoch': 0.63},                                             
{'loss': 1.8209, 'grad_norm': 0.575791597366333, 'learning_rate': 0.00017142857142857143, 'epoch': 0.68},                                
{'loss': 1.7856, 'grad_norm': 0.5675970315933228, 'learning_rate': 0.00016785714285714288, 'epoch': 0.73},                               
{'loss': 1.7774, 'grad_norm': 0.5511942505836487, 'learning_rate': 0.00016428571428571428, 'epoch': 0.78},                               
{'loss': 1.7988, 'grad_norm': 0.602877676486969, 'learning_rate': 0.00016071428571428573, 'epoch': 0.83},                                
{'loss': 1.7391, 'grad_norm': 0.5234426856040955, 'learning_rate': 0.00015714285714285716, 'epoch': 0.88},                                     
{'loss': 1.7603, 'grad_norm': 0.5013231039047241, 'learning_rate': 0.0001535714285714286, 'epoch': 0.93},                                
{'loss': 1.7157, 'grad_norm': 0.4964154064655304, 'learning_rate': 0.00015000000000000001, 'epoch': 0.98},
{'loss': 1.6768, 'grad_norm': 0.8613666296005249, 'learning_rate': 0.00014642857142857141, 'epoch': 1.0},                                
{'loss': 1.6704, 'grad_norm': 0.5362224578857422, 'learning_rate': 0.00014285714285714287, 'epoch': 1.05},                               
{'loss': 1.6685, 'grad_norm': 0.5697504878044128, 'learning_rate': 0.0001392857142857143, 'epoch': 1.1},                                 
{'loss': 1.6533, 'grad_norm': 0.5336169600486755, 'learning_rate': 0.00013571428571428572, 'epoch': 1.15},                                         
{'loss': 1.5977, 'grad_norm': 0.5094213485717773, 'learning_rate': 0.00013214285714285715, 'epoch': 1.2},                                
{'loss': 1.618, 'grad_norm': 0.5517016053199768, 'learning_rate': 0.00012857142857142858, 'epoch': 1.24},                                
{'loss': 1.5959, 'grad_norm': 0.5498159527778625, 'learning_rate': 0.000125, 'epoch': 1.29},                                             
{'loss': 1.582, 'grad_norm': 0.5150924324989319, 'learning_rate': 0.00012142857142857143, 'epoch': 1.34},                                
{'loss': 1.5582, 'grad_norm': 0.5114626884460449, 'learning_rate': 0.00011785714285714287, 'epoch': 1.39},                               
{'loss': 1.5922, 'grad_norm': 0.5377836227416992, 'learning_rate': 0.00011428571428571428, 'epoch': 1.44},                               
{'loss': 1.5858, 'grad_norm': 0.5432108044624329, 'learning_rate': 0.00011071428571428572, 'epoch': 1.49},                               
{'loss': 1.5548, 'grad_norm': 0.5418819785118103, 'learning_rate': 0.00010714285714285715, 'epoch': 1.54},                               
{'loss': 1.5343, 'grad_norm': 0.5375036001205444, 'learning_rate': 0.00010357142857142859, 'epoch': 1.59},                               
{'loss': 1.5731, 'grad_norm': 0.5410676598548889, 'learning_rate': 0.0001, 'epoch': 1.63},                                               
{'loss': 1.5515, 'grad_norm': 0.5826249718666077, 'learning_rate': 9.642857142857143e-05, 'epoch': 1.68},                                
{'loss': 1.4993, 'grad_norm': 0.5259567499160767, 'learning_rate': 9.285714285714286e-05, 'epoch': 1.73},                                
{'loss': 1.5134, 'grad_norm': 0.5680722594261169, 'learning_rate': 8.92857142857143e-05, 'epoch': 1.78},                                 
{'loss': 1.5205, 'grad_norm': 0.5437228083610535, 'learning_rate': 8.571428571428571e-05, 'epoch': 1.83},                                
{'loss': 1.4769, 'grad_norm': 0.5818796753883362, 'learning_rate': 8.214285714285714e-05, 'epoch': 1.88},                                
{'loss': 1.5015, 'grad_norm': 0.5548647046089172, 'learning_rate': 7.857142857142858e-05, 'epoch': 1.93},                                
{'loss': 1.4566, 'grad_norm': 0.6148443818092346, 'learning_rate': 7.500000000000001e-05, 'epoch': 1.98},                                
{'loss': 1.4744, 'grad_norm': 1.0614022016525269, 'learning_rate': 7.142857142857143e-05, 'epoch': 2.0},                                 
{'loss': 1.407, 'grad_norm': 0.6057455539703369, 'learning_rate': 6.785714285714286e-05, 'epoch': 2.05},                                 
{'loss': 1.4714, 'grad_norm': 0.5705564022064209, 'learning_rate': 6.428571428571429e-05, 'epoch': 2.1},                                 
{'loss': 1.4561, 'grad_norm': 0.6013953685760498, 'learning_rate': 6.0714285714285715e-05, 'epoch': 2.15},                               
{'loss': 1.4123, 'grad_norm': 0.6325250864028931, 'learning_rate': 5.714285714285714e-05, 'epoch': 2.2},                                 
{'loss': 1.3754, 'grad_norm': 0.5862188935279846, 'learning_rate': 5.3571428571428575e-05, 'epoch': 2.24},                               
{'loss': 1.3836, 'grad_norm': 0.5911550521850586, 'learning_rate': 5e-05, 'epoch': 2.29},                                                
{'loss': 1.3952, 'grad_norm': 0.6269718408584595, 'learning_rate': 4.642857142857143e-05, 'epoch': 2.34},                                
{'loss': 1.3756, 'grad_norm': 0.6818053722381592, 'learning_rate': 4.2857142857142856e-05, 'epoch': 2.39},                               
{'loss': 1.3878, 'grad_norm': 0.6070712208747864, 'learning_rate': 3.928571428571429e-05, 'epoch': 2.44},                                
{'loss': 1.3925, 'grad_norm': 0.6445412635803223, 'learning_rate': 3.571428571428572e-05, 'epoch': 2.49},                                
{'loss': 1.3452, 'grad_norm': 0.587174654006958, 'learning_rate': 3.2142857142857144e-05, 'epoch': 2.54},                                
{'loss': 1.3746, 'grad_norm': 0.5855469703674316, 'learning_rate': 2.857142857142857e-05, 'epoch': 2.59},                                
{'loss': 1.401, 'grad_norm': 0.5866568684577942, 'learning_rate': 2.5e-05, 'epoch': 2.63},                                               
{'loss': 1.3266, 'grad_norm': 0.6086129546165466, 'learning_rate': 2.1428571428571428e-05, 'epoch': 2.68},
{'loss': 1.3283, 'grad_norm': 0.6174590587615967, 'learning_rate': 1.785714285714286e-05, 'epoch': 2.73},                                
{'loss': 1.356, 'grad_norm': 0.6122947335243225, 'learning_rate': 1.4285714285714285e-05, 'epoch': 2.78},                                
{'loss': 1.3551, 'grad_norm': 0.5956411361694336, 'learning_rate': 1.0714285714285714e-05, 'epoch': 2.83},                               
{'loss': 1.3722, 'grad_norm': 0.6382566094398499, 'learning_rate': 7.142857142857143e-06, 'epoch': 2.88},                                
{'loss': 1.3892, 'grad_norm': 0.5848384499549866, 'learning_rate': 3.5714285714285714e-06, 'epoch': 2.93}]

# 提取数据
epochs = [d['epoch'] for d in data]
losses = [d['loss'] for d in data]

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 创建图表
fig, ax = plt.subplots(1, 1, figsize=(12, 8))

# 损失值变化
ax.plot(epochs, losses, 'b-', linewidth=3, marker='o', markersize=6, 
        markerfacecolor='lightblue', markeredgecolor='blue', markeredgewidth=2)
ax.set_title('训练损失曲线', fontsize=18, fontweight='bold', pad=20)
ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
ax.set_ylabel('Loss', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, linewidth=0.8)
ax.set_ylim(min(losses) * 0.95, max(losses) * 1.05)

# 美化图表
ax.tick_params(axis='both', which='major', labelsize=12)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

# 添加损失值变化的文本注释
start_loss = losses[0]
end_loss = losses[-1]
improvement = ((start_loss - end_loss) / start_loss * 100)
# ax.text(0.02, 0.98, f'初始损失: {start_loss:.4f}\n最终损失: {end_loss:.4f}\n改善: {improvement:.1f}%', 
#         transform=ax.transAxes, fontsize=12, verticalalignment='top',
#         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout()

# 保存图片 - 添加这行来保存为高质量图片
plt.savefig('loss_curve.png', dpi=300, bbox_inches='tight', 
            facecolor='white', edgecolor='none')
print("损失曲线图已保存为: loss_curve.png")

# plt.show()

# 打印损失统计信息
print("=== 损失曲线统计 ===")
print(f"训练轮次范围: {min(epochs):.2f} - {max(epochs):.2f}")
print(f"最初损失: {losses[0]:.4f}")
print(f"最终损失: {losses[-1]:.4f}")
print(f"损失降低: {((losses[0] - losses[-1]) / losses[0] * 100):.2f}%")
print(f"最低损失: {min(losses):.4f}")
print(f"最高损失: {max(losses):.4f}")