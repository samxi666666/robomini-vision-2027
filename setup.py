from setuptools import setup, find_packages

setup(
    name='robomini_aim', version='0.6.0',
    packages=find_packages(include=['energy_aim', 'energy_aim.*']),
    data_files=[('share/ament_index/resource_index/packages',['resource/robomini_aim']),
                ('share/robomini_aim',['package.xml'])],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Codex-assisted baseline', maintainer_email='codex@local.invalid',
    description='Visual aiming for ROBOMINI simulation; no hardware transport.',
    license='MIT',
    entry_points={'console_scripts':['robomini_aim = energy_aim.ros_node:main']},
)
