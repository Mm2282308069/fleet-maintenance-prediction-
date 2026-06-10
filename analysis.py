import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta

np.random.seed(13)
n = 700

vehicles = [f'V{str(i).zfill(3)}' for i in range(1, 51)]
vehicle_types = ['Bus', 'Truck', 'Van', 'Locomotive', 'Tram']
maintenance_types = ['Preventive', 'Corrective', 'Predictive']
components = ['Engine', 'Brakes', 'Transmission', 'Electrical', 'Suspension']

dates = [datetime(2024, 1, 1) + timedelta(days=i % 365) for i in range(n)]

df = pd.DataFrame({
    'date': dates,
    'vehicle_id': np.random.choice(vehicles, n),
    'vehicle_type': np.random.choice(vehicle_types, n),
    'component': np.random.choice(components, n),
    'maintenance_type': np.random.choice(maintenance_types, n, p=[0.5, 0.3, 0.2]),
    'downtime_hours': np.round(np.random.uniform(0.5, 24, n), 1),
    'repair_cost': np.round(np.random.uniform(200, 5000, n), 2),
    'mileage_at_failure': np.random.randint(10000, 200000, n),
    'technician_hours': np.round(np.random.uniform(1, 12, n), 1),
    'failure_severity': np.random.choice(['Low', 'Medium', 'High'], n, p=[0.5, 0.35, 0.15]),
})

df['month'] = pd.to_datetime(df['date']).dt.month
df['total_cost'] = df['repair_cost'] + df['technician_hours'] * 50

print("=" * 55)
print("FLEET MAINTENANCE ANALYSIS – KPI SUMMARY")
print("=" * 55)
print(f"Total Maintenance Events:   {len(df):,}")
print(f"Total Maintenance Cost:     €{df['total_cost'].sum():,.0f}")
print(f"Avg Downtime per Event:     {df['downtime_hours'].mean():.1f} hrs")
print(f"Avg Repair Cost:            €{df['repair_cost'].mean():,.0f}")
print(f"High Severity Events:       {(df['failure_severity']=='High').sum()} ({(df['failure_severity']=='High').mean()*100:.1f}%)")
print(f"Preventive vs Corrective:   {(df['maintenance_type']=='Preventive').mean()*100:.1f}% preventive")

print("\nCost by Vehicle Type:")
type_cost = df.groupby('vehicle_type').agg(
    total_cost=('total_cost', 'sum'),
    avg_downtime=('downtime_hours', 'mean'),
    event_count=('vehicle_id', 'count')
).round(2).sort_values('total_cost', ascending=False)
print(type_cost)

fig = plt.figure(figsize=(14, 10))
fig.suptitle('Fleet Maintenance Prediction Analysis (2024)',
             fontsize=14, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
comp_cost = df.groupby('component')['total_cost'].sum().sort_values(ascending=False)
colors_bar = ['#c00000', '#e36c0a', '#1f4e79', '#375623', '#7030a0']
ax1.bar(comp_cost.index, comp_cost.values, color=colors_bar)
ax1.set_title('Total Maintenance Cost by Component', fontweight='bold')
ax1.set_ylabel('Cost (€)')
ax1.tick_params(axis='x', rotation=15)
for i, (bar, val) in enumerate(zip(ax1.patches, comp_cost.values)):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
             f'€{val:,.0f}', ha='center', va='bottom', fontsize=7)

ax2 = fig.add_subplot(gs[0, 1])
maint_counts = df['maintenance_type'].value_counts()
colors_pie = ['#375623', '#e36c0a', '#1f4e79']
ax2.pie(maint_counts.values, labels=maint_counts.index, colors=colors_pie,
        autopct='%1.1f%%', startangle=90)
ax2.set_title('Maintenance Type Distribution', fontweight='bold')

ax3 = fig.add_subplot(gs[1, 0])
monthly_cost = df.groupby('month')['total_cost'].sum()
ax3.plot(monthly_cost.index, monthly_cost.values, marker='o', color='#1f4e79', linewidth=2)
ax3.fill_between(monthly_cost.index, monthly_cost.values, alpha=0.15, color='#1f4e79')
ax3.set_title('Monthly Maintenance Cost Trend', fontweight='bold')
ax3.set_xlabel('Month')
ax3.set_ylabel('Cost (€)')
ax3.set_xticks(range(1, 13))
ax3.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun',
                     'Jul','Aug','Sep','Oct','Nov','Dec'], fontsize=8)

ax4 = fig.add_subplot(gs[1, 1])
for vtype, color in zip(vehicle_types, ['#1f4e79','#c00000','#375623','#e36c0a','#7030a0']):
    subset = df[df['vehicle_type'] == vtype]
    ax4.scatter(subset['mileage_at_failure'], subset['repair_cost'],
                alpha=0.4, label=vtype, color=color, s=20)
ax4.set_title('Mileage vs Repair Cost by Vehicle Type', fontweight='bold')
ax4.set_xlabel('Mileage at Failure (km)')
ax4.set_ylabel('Repair Cost (€)')
ax4.legend(fontsize=8)

plt.savefig('fleet_maintenance.png', dpi=150, bbox_inches='tight')
print("\nChart saved as fleet_maintenance.png")