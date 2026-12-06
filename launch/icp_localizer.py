"""
Launch file for the ICP localizer.

WHAT TO WRITE
    Copy launch/test_pf.py and change only the localizer Node:
        executable='pf.py'   ->  executable='icp_localizer.py'
        name='my_pf'         ->  name='icp_localizer'
    Keep the map_server + lifecycle_manager nodes and the use_sim_time arg
    (bag playback uses --clock, so sim time must be true).

    Optional: also launch rviz2 with rviz/icp.rviz once you've saved that
    config (Node(package='rviz2', executable='rviz2', arguments=['-d', path])).

USAGE
    ros2 launch robot_localization icp_localizer.py map_yaml:=<abs path>/maps/mac_1st_floor_final.yaml
"""
<<<<<<< HEAD

=======
>>>>>>> 71aa543e832edf48a036dd1fef7bb1f1d7da6fd0
import os
from ament_index_python.packages import get_package_share_directory
from launch.actions import LaunchDescription 
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

<<<<<<< HEAD
=======
def generate_launch_description(): 
    share = get_package_share_directory('robot_localization')

    map_file = DeclareLaunchArgument('map_yaml', default_value = os.path.join(share, 'maps', 'mac_1st_floor_final.yaml'))

    use_sim_time = DeclareLaunchArgument('use_sim_time', default_value = 'true')
    use_rviz = DeclareLaunchArgument('rviz', default_value = 'true')

    sim_time  = {'use_sim_time' : LaunchConfiguration('use_sim_time')}

    return LaunchDescription([map_file, use_sim_time, use_rviz, 
                            # node that reads 1st mac floor yaml and makes occupancy grid available
                            Node (package = 'nav2_map_server', 
                                executable = 'map_server', 
                                name = 'map_server',
                                parameters = [{'yaml_filename' : LaunchConfiguration('map_yaml')}, sim_time],
                                output = 'screen'),
                                
                            # configures map_server
                            Node (package = 'nav2_lifecycle_manager', 
                                  executable = 'lifecycle_manager',
                                  output = 'screen', 
                                  emulate_tty = True,  
                                  parameters = [sim_time, {'autostart' : True}, 
                                                {'node_names' : [map_server]}]), 

                            # actual localizer 
                            Node (package = 'robot_localization', 
                                  exectuable = 'icp_localizer.py', 
                                  name = 'icp_localizer', 
                                  parameters = [sim_time], 
                                  emulaet_tty = True, 
                                  output = 'screen'), 

                            # runs rviz
                            Node (package = 'rviz2', 
                                  executable = 'rviz2', 
                                  name = 'rviz2', 
                                  arguments = ['-d',os.path.join(share, 'rviz', 'icp.rviz')],
                                  parameters = [sim_time],
                                  condition = IfCondition(LaunchConfiguration('rviz')), 
                                  output = 'screen')])





>>>>>>> 71aa543e832edf48a036dd1fef7bb1f1d7da6fd0
