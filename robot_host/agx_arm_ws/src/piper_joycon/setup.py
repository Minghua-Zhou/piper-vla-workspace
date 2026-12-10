from setuptools import find_packages, setup

setup(name='piper_joycon', version='0.7.3', packages=find_packages(exclude=['tests']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/piper_joycon']),
                  ('share/piper_joycon', ['package.xml', 'README.md'])],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='minghuaz', maintainer_email='zzzmh63@gmail.com',
      description='Joy-Con motion and stick Cartesian teleoperation of PiPER',
      license='Apache-2.0', entry_points={'console_scripts': ['teleop=piper_joycon.cli:main']})
